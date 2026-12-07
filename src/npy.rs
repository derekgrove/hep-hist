//! NumPy's `.npy` format, the arrays of a UHI zip file: a magic string, a version, a header (a Python dict literal
//! naming the dtype, the order and the shape), then the numbers.
//!
//! Read: versions 1.0, 2.0 and 3.0; little- and big-endian integers of 1, 2, 4 and 8 bytes, signed and unsigned,
//! and 32- and 64-bit floats; C and Fortran order (boost-histogram's arrays are often Fortran-ordered). Written:
//! version 1.0, `<i8` or `<f8`, C order, padded to 64 bytes as `numpy.save` pads it, so that the bytes are those
//! NumPy writes for the same array.

use crate::array::{Array, Numbers};
use crate::error::{invalid, Error, Result};
use crate::storage::ArrayRef;

const MAGIC: &[u8] = b"\x93NUMPY";
/// Longer headers than this are refused (NumPy itself refuses those above 10,000 bytes by default).
const MAX_HEADER: usize = 65_536;
/// NumPy's own limit on the number of dimensions; a UHI array has at most `MAX_AXES` (64) of them.
const MAX_DIMS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Signed,
    Unsigned,
    Float,
}

/// Reads one `.npy` file; `at` names it in errors.
pub(crate) fn read(bytes: &[u8], at: &str) -> Result<Array> {
    let bad = |reason: String| invalid(at, reason);
    if !bytes.starts_with(MAGIC) {
        return Err(bad("not a .npy array (no \\x93NUMPY magic string)".into()));
    }
    if bytes.len() < 10 {
        return Err(bad(format!(
            "a .npy file of {} bytes, cut short in its header",
            bytes.len()
        )));
    }
    let (major, minor) = (bytes[6], bytes[7]);
    let (header_start, header_len) = match (major, minor) {
        (1, 0) => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        (2 | 3, 0) if bytes.len() < 12 => {
            return Err(bad(format!(
                "a .npy file of {} bytes, cut short in its header",
                bytes.len()
            )))
        }
        (2 | 3, 0) => (
            12,
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        ),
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
    let header = bytes
        .get(header_start..header_start + header_len)
        .ok_or_else(|| {
            bad(format!(
                "the .npy header of {header_len} bytes is cut short at {} bytes",
                bytes.len()
            ))
        })?;
    let header =
        std::str::from_utf8(header).map_err(|_| bad("the .npy header is not text".into()))?;
    let (descr, fortran, shape) = parse_header(header)
        .map_err(|r| bad(format!("{r} in the .npy header {:?}", header.trim_end())))?;
    let (kind, size, big_endian) =
        dtype(&descr).ok_or_else(|| Error::Unsupported(format!("{at}: .npy dtype {descr:?}")))?;
    if shape.len() > MAX_DIMS {
        return Err(bad(format!(
            "an array of {} dimensions (at most {MAX_DIMS})",
            shape.len()
        )));
    }
    // Every product of dimensions below is at most `count`, unless `count` is 0 (and then nothing is reordered).
    let count = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| bad(format!("the shape {shape:?} overflows")))?;
    let data = &bytes[header_start + header_len..];
    if count.checked_mul(size) != Some(data.len()) {
        return Err(bad(format!(
            "{} bytes of data for shape {shape:?} of {descr} ({count} numbers of {size} bytes)",
            data.len()
        )));
    }
    let numbers = decode(data, kind, size, big_endian);
    let numbers = if fortran && shape.len() > 1 && count > 0 {
        match numbers {
            Numbers::Int(v) => Numbers::Int(fortran_to_c(&v, &shape)),
            Numbers::Float(v) => Numbers::Float(fortran_to_c(&v, &shape)),
        }
    } else {
        numbers
    };
    Ok(Array { shape, numbers })
}

/// `.npy` bytes of an array of this shape (empty for a single number), as `numpy.save` writes them.
pub(crate) fn write(shape: &[usize], array: ArrayRef<'_>) -> Vec<u8> {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    let shape = match dims.len() {
        1 => format!("({},)", dims[0]),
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
    // A shape of at most a few dimensions keeps the header far below 65,536 bytes.
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    match array {
        ArrayRef::Int(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        ArrayRef::Float(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
    }
    out
}

/// The kind, size and byte order of the dtypes read.
fn dtype(descr: &str) -> Option<(Kind, usize, bool)> {
    let bytes = descr.as_bytes();
    if bytes.len() != 3 {
        return None;
    }
    let kind = match bytes[1] {
        b'i' => Kind::Signed,
        b'u' => Kind::Unsigned,
        b'f' => Kind::Float,
        _ => return None,
    };
    let size = match (kind, bytes[2]) {
        (Kind::Float, b'4') => 4,
        (Kind::Float, b'8') => 8,
        (Kind::Float, _) => return None,
        (_, b'1') => 1,
        (_, b'2') => 2,
        (_, b'4') => 4,
        (_, b'8') => 8,
        _ => return None,
    };
    let big_endian = match bytes[0] {
        b'<' => false,
        b'>' => true,
        b'|' if size == 1 => false,
        _ => return None,
    };
    Some((kind, size, big_endian))
}

fn decode(data: &[u8], kind: Kind, size: usize, big_endian: bool) -> Numbers {
    let word = |chunk: &[u8]| {
        let mut b = [0u8; 8];
        if big_endian {
            b[8 - size..].copy_from_slice(chunk);
            u64::from_be_bytes(b)
        } else {
            b[..size].copy_from_slice(chunk);
            u64::from_le_bytes(b)
        }
    };
    let chunks = data.chunks_exact(size);
    match kind {
        Kind::Float if size == 4 => Numbers::Float(
            chunks
                .map(|c| f32::from_bits(word(c) as u32) as f64)
                .collect(),
        ),
        Kind::Float => Numbers::Float(chunks.map(|c| f64::from_bits(word(c))).collect()),
        Kind::Signed => {
            let shift = 64 - 8 * size as u32;
            Numbers::Int(
                chunks
                    .map(|c| ((word(c) << shift) as i64) >> shift)
                    .collect(),
            )
        }
        Kind::Unsigned => {
            let words: Vec<u64> = chunks.map(word).collect();
            if words.iter().all(|&w| w <= i64::MAX as u64) {
                Numbers::Int(words.into_iter().map(|w| w as i64).collect())
            } else {
                // Beyond i64: kept as the nearest f64, which an int storage then refuses as out of range.
                Numbers::Float(words.into_iter().map(|w| w as f64).collect())
            }
        }
    }
}

/// Fortran order (first axis fastest) to C order (last axis fastest), for `data.len()` the product of `shape`,
/// which is not 0: the strides, products of dimensions, are then at most `data.len()`.
fn fortran_to_c<T: Copy + Default>(data: &[T], shape: &[usize]) -> Vec<T> {
    let mut strides = vec![1usize; shape.len()];
    for d in (0..shape.len() - 1).rev() {
        strides[d] = strides[d + 1].saturating_mul(shape[d + 1]);
    }
    let mut out = vec![T::default(); data.len()];
    let mut index = vec![0usize; shape.len()];
    for &x in data {
        out[index
            .iter()
            .zip(&strides)
            .map(|(i, s)| i * s)
            .sum::<usize>()] = x;
        for d in 0..shape.len() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    out
}

/// The dtype, order and shape of a header such as `{'descr': '<f8', 'fortran_order': False, 'shape': (4, 5), }`.
fn parse_header(text: &str) -> std::result::Result<(String, bool, Vec<usize>), String> {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
    };
    let (mut descr, mut fortran, mut shape) = (None, None, None);
    p.expect(b'{')?;
    loop {
        p.ws();
        if p.eat(b'}') {
            break;
        }
        let key = p.string()?;
        p.ws();
        p.expect(b':')?;
        p.ws();
        match key.as_str() {
            "descr" => {
                descr =
                    Some(p.string().map_err(|_| {
                        "a structured dtype (not one number per element)".to_string()
                    })?)
            }
            "fortran_order" => fortran = Some(p.boolean()?),
            "shape" => shape = Some(p.tuple()?),
            other => return Err(format!("the key {other:?}")),
        }
        p.ws();
        if !p.eat(b',') {
            p.ws();
            p.expect(b'}')?;
            break;
        }
    }
    if !p.s[p.i..].iter().all(|c| c.is_ascii_whitespace()) {
        return Err("text after the dict".into());
    }
    match (descr, fortran, shape) {
        (Some(d), Some(f), Some(s)) => Ok((d, f, s)),
        _ => Err("descr, fortran_order or shape missing".into()),
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.s.get(self.i).is_some_and(|c| c.is_ascii_whitespace()) {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        let hit = self.s.get(self.i) == Some(&c);
        self.i += hit as usize;
        hit
    }

    fn expect(&mut self, c: u8) -> std::result::Result<(), String> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(format!("{:?} expected at byte {}", c as char, self.i))
        }
    }

    /// A quoted string without escapes.
    fn string(&mut self) -> std::result::Result<String, String> {
        let quote = match self.s.get(self.i) {
            Some(&q @ (b'\'' | b'"')) => q,
            _ => return Err(format!("a string expected at byte {}", self.i)),
        };
        let start = self.i + 1;
        let len = self.s[start..]
            .iter()
            .position(|&c| c == quote)
            .ok_or("an unterminated string")?;
        let s = &self.s[start..start + len];
        if s.contains(&b'\\') {
            return Err("an escape in a string".into());
        }
        self.i = start + len + 1;
        Ok(String::from_utf8_lossy(s).into_owned())
    }

    fn boolean(&mut self) -> std::result::Result<bool, String> {
        for (word, value) in [(&b"True"[..], true), (&b"False"[..], false)] {
            if self.s[self.i..].starts_with(word) {
                self.i += word.len();
                return Ok(value);
            }
        }
        Err(format!("True or False expected at byte {}", self.i))
    }

    /// `()`, `(3,)`, `(4, 5)`, `(4, 5,)`.
    fn tuple(&mut self) -> std::result::Result<Vec<usize>, String> {
        self.expect(b'(')?;
        let mut dims = Vec::new();
        loop {
            self.ws();
            if self.eat(b')') {
                return Ok(dims);
            }
            let start = self.i;
            while self.s.get(self.i).is_some_and(u8::is_ascii_digit) {
                self.i += 1;
            }
            let digits = std::str::from_utf8(&self.s[start..self.i]).unwrap_or_default();
            dims.push(
                digits
                    .parse()
                    .map_err(|_| format!("a dimension expected at byte {start}"))?,
            );
            self.ws();
            if !self.eat(b',') {
                self.ws();
                self.expect(b')')?;
                return Ok(dims);
            }
        }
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
            assert_eq!(a.into_f64(), [3.5]);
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
