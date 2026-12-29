//! NumPy `.npy` reader and writer for UHI zip entries.
//!
//! Reading supports `.npy` versions 1.0, 2.0, and 3.0; little- and big-endian signed/unsigned 1-, 2-, 4-, and 8-byte
//! integers and 32-/64-bit floats; and both C and Fortran order (`boost-histogram` often emits Fortran-ordered arrays).
//! Writing emits version 1.0 (`<i8` or `<f8`, C order), padded to a 64-byte boundary to match `numpy.save` byte-for-byte.

use crate::array::{cell_count, column_major, gather, Array, Numbers};
use crate::error::{invalid, Error, Result};
use crate::storage::ArrayRef;

const MAGIC: &[u8] = b"\x93NUMPY";
/// Maximum accepted `.npy` header size (NumPy defaults to 10,000 bytes).
const MAX_HEADER: usize = 65_536;
/// Maximum number of dimensions (NumPy's limit; matches `MAX_AXES`).
const MAX_DIMS: usize = 64;

/// Decodes a single `.npy` buffer; `at` identifies the entry in error messages.
pub(crate) fn read(bytes: &[u8], at: &str) -> Result<Array> {
    let bad = |reason: String| invalid(at, reason);
    let size = bytes.len();
    let cut_short = || {
        bad(format!(
            "a .npy file of {size} bytes, cut short in its header"
        ))
    };
    if !bytes.starts_with(MAGIC) {
        return Err(bad("not a .npy array (no \\x93NUMPY magic string)".into()));
    }
    let &[_, _, _, _, _, _, major, minor, low, high] = bytes.first_chunk().ok_or_else(cut_short)?;
    let (start, header_len) = match (major, minor) {
        (1, 0) => (10, u16::from_le_bytes([low, high]) as usize),
        (2 | 3, 0) => {
            let length = bytes[8..].first_chunk().ok_or_else(cut_short)?;
            (12, u32::from_le_bytes(*length) as usize)
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "{at}: .npy version {major}.{minor}"
            )))
        }
    };
    if header_len > MAX_HEADER {
        return Err(bad(format!(
            "a .npy header of {header_len} bytes (at most {MAX_HEADER} are read)"
        )));
    }
    let (header, data) = bytes[start..].split_at_checked(header_len).ok_or_else(|| {
        bad(format!(
            "the .npy header of {header_len} bytes is cut short at {size} bytes"
        ))
    })?;
    let header =
        std::str::from_utf8(header).map_err(|_| bad("the .npy header is not text".into()))?;
    let (descr, fortran, shape) = parse_header(header)
        .map_err(|r| bad(format!("{r} in the .npy header {:?}", header.trim_end())))?;
    let (kind, size, big_endian) =
        dtype(descr).ok_or_else(|| Error::Unsupported(format!("{at}: .npy dtype {descr:?}")))?;
    if shape.len() > MAX_DIMS {
        return Err(bad(format!(
            "an array of {} dimensions (at most {MAX_DIMS})",
            shape.len()
        )));
    }
    let count = cell_count(&shape);
    if count == usize::MAX {
        return Err(bad(format!("the shape {shape:?} overflows")));
    }
    if count.checked_mul(size) != Some(data.len()) {
        return Err(bad(format!(
            "{} bytes of data for shape {shape:?} of {descr} ({count} numbers of {size} bytes)",
            data.len()
        )));
    }
    let mut numbers = decode(data, kind, big_endian);
    if fortran && shape.len() > 1 {
        let strides = column_major(&shape);
        numbers = match numbers {
            Numbers::Int(v) => Numbers::Int(gather(&v, &shape, &strides, 0)),
            Numbers::Float(v) => Numbers::Float(gather(&v, &shape, &strides, 0)),
        };
    }
    Ok(Array { shape, numbers })
}

/// Encodes `array` with `shape` (empty for a scalar) into `.npy` v1.0 bytes matching `numpy.save`.
pub(crate) fn write(shape: &[usize], array: ArrayRef<'_>) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape = match &dims[..] {
        [length] => format!("({length},)"),
        _ => format!("({})", dims.join(", ")),
    };
    let descr = match array {
        ArrayRef::Int(_) => "<i8",
        ArrayRef::Float(_) => "<f8",
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    let padding = 64 - (MAGIC.len() + 4 + header.len() + 1) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + 8 * array.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    // With at most `MAX_AXES` (64) dimensions, the header length is always well under `u16::MAX`.
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    array.write_le_bytes(&mut out);
    out
}

/// Parses a supported NumPy dtype descriptor into `(kind, byte_size, big_endian)`.
fn dtype(descr: &str) -> Option<(&str, usize, bool)> {
    let (order, kind) = descr.split_at_checked(1)?;
    let size = match kind {
        "i1" | "u1" => 1,
        "i2" | "u2" => 2,
        "i4" | "u4" | "f4" => 4,
        "i8" | "u8" | "f8" => 8,
        _ => return None,
    };
    match order {
        "<" => Some((kind, size, false)),
        ">" => Some((kind, size, true)),
        "|" if size == 1 => Some((kind, size, false)),
        _ => None,
    }
}

/// Decodes raw numeric bytes for any dtype `kind` returned by [`dtype`].
pub(crate) fn decode(data: &[u8], kind: &str, big_endian: bool) -> Numbers {
    /// Decodes fixed-width elements, reversing byte order when `big_endian` is true.
    fn each<const SIZE: usize, T>(
        data: &[u8],
        big_endian: bool,
        number: impl Fn([u8; SIZE]) -> T,
    ) -> Vec<T> {
        let number = |chunk: &[u8]| {
            let mut bytes = [0; SIZE];
            bytes.copy_from_slice(chunk);
            if big_endian {
                bytes.reverse();
            }
            number(bytes)
        };
        data.chunks_exact(SIZE).map(number).collect()
    }
    match kind {
        "i1" => Numbers::Int(each(data, big_endian, |b| i8::from_le_bytes(b).into())),
        "i2" => Numbers::Int(each(data, big_endian, |b| i16::from_le_bytes(b).into())),
        "i4" => Numbers::Int(each(data, big_endian, |b| i32::from_le_bytes(b).into())),
        "i8" => Numbers::Int(each(data, big_endian, i64::from_le_bytes)),
        "u1" => Numbers::Int(each(data, big_endian, |b| u8::from_le_bytes(b).into())),
        "u2" => Numbers::Int(each(data, big_endian, |b| u16::from_le_bytes(b).into())),
        "u4" => Numbers::Int(each(data, big_endian, |b| u32::from_le_bytes(b).into())),
        "u8" => Numbers::from_u64(each(data, big_endian, u64::from_le_bytes)),
        "f4" => Numbers::Float(each(data, big_endian, |b| f32::from_le_bytes(b).into())),
        _ => Numbers::Float(each(data, big_endian, f64::from_le_bytes)),
    }
}

/// Parses a Python dict `.npy` header such as `{'descr': '<f8', 'fortran_order': False, 'shape': (4, 5), }`.
fn parse_header(text: &str) -> Result<(&str, bool, Vec<usize>), String> {
    let mut parser = Parser { text, rest: text };
    let (mut descr, mut fortran, mut shape) = (None, None, None);
    parser.expect("{")?;
    parser.items("}", |p| {
        let key = p.string()?;
        p.expect(":")?;
        match key {
            "descr" => {
                let structured = "a structured dtype (not one number per element)";
                descr = Some(p.string().map_err(|_| structured)?);
            }
            "fortran_order" => fortran = Some(p.boolean()?),
            "shape" => {
                let mut dims = Vec::new();
                p.expect("(")?;
                p.items(")", |p| {
                    dims.push(p.dimension()?);
                    Ok(())
                })?;
                shape = Some(dims);
            }
            other => return Err(format!("the key {other:?}")),
        }
        Ok(())
    })?;
    if !parser.rest.trim_ascii_start().is_empty() {
        return Err("text after the dict".into());
    }
    match (descr, fortran, shape) {
        (Some(descr), Some(fortran), Some(shape)) => Ok((descr, fortran, shape)),
        _ => Err("descr, fortran_order or shape missing".into()),
    }
}

/// Minimal tokenizer for Python dict/tuple literals in `.npy` headers.
struct Parser<'a> {
    text: &'a str,
    /// Unparsed suffix of `text`.
    rest: &'a str,
}

impl<'a> Parser<'a> {
    fn eat(&mut self, token: &str) -> bool {
        self.rest = self.rest.trim_ascii_start();
        let rest = self.rest.strip_prefix(token);
        self.rest = rest.unwrap_or(self.rest);
        rest.is_some()
    }

    fn expected(&self, what: &str) -> String {
        let at = self.text.len() - self.rest.len();
        format!("{what} expected at byte {at}")
    }

    fn expect(&mut self, token: &str) -> Result<(), String> {
        if self.eat(token) {
            Ok(())
        } else {
            Err(self.expected(&format!("'{token}'")))
        }
    }

    /// Parses a comma-separated sequence (allowing an optional trailing comma) terminated by `close`.
    fn items(
        &mut self,
        close: &str,
        mut item: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        while !self.eat(close) {
            item(self)?;
            if !self.eat(",") {
                return self.expect(close);
            }
        }
        Ok(())
    }

    /// Parses a single- or double-quoted string literal (escape sequences are rejected).
    fn string(&mut self) -> Result<&'a str, String> {
        let quote = if self.eat("'") {
            '\''
        } else if self.eat("\"") {
            '"'
        } else {
            return Err(self.expected("a string"));
        };
        let (string, rest) = self
            .rest
            .split_once(quote)
            .ok_or("an unterminated string")?;
        if string.contains('\\') {
            return Err("an escape in a string".into());
        }
        self.rest = rest;
        Ok(string)
    }

    fn boolean(&mut self) -> Result<bool, String> {
        if self.eat("True") {
            Ok(true)
        } else if self.eat("False") {
            Ok(false)
        } else {
            Err(self.expected("True or False"))
        }
    }

    fn dimension(&mut self) -> Result<usize, String> {
        self.rest = self.rest.trim_ascii_start();
        let rest = self.rest.trim_start_matches(|c: char| c.is_ascii_digit());
        let digits = &self.rest[..self.rest.len() - rest.len()];
        let dimension = digits.parse().map_err(|_| self.expected("a dimension"))?;
        self.rest = rest;
        Ok(dimension)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_npy(major: u8, minor: u8, header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[major, minor]);
        if major == 1 {
            out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn versions_1_0_2_0_and_3_0_are_accepted() {
        let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }\n";
        let data = 3.5_f64.to_le_bytes();
        for major in [1u8, 2, 3] {
            let bytes = make_npy(major, 0, header, &data);
            let a = read(&bytes, "test.npy").unwrap();
            assert_eq!(a.shape, [1]);
            assert_eq!(a.numbers.into_f64(), [3.5]);
        }
    }

    #[test]
    fn non_zero_minor_and_unknown_major_versions_are_refused() {
        let header = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }\n";
        let data = 3.5_f64.to_le_bytes();
        for (major, minor) in [(1, 1), (1, 9), (2, 1), (2, 5), (3, 1), (4, 0), (0, 0)] {
            let bytes = make_npy(major, minor, header, &data);
            let err = read(&bytes, "test.npy").unwrap_err();
            assert!(
                matches!(err, Error::Unsupported(_)),
                "{major}.{minor}: {err}"
            );
            assert_eq!(
                err.to_string(),
                format!("unsupported: test.npy: .npy version {major}.{minor}")
            );
        }
    }
}
