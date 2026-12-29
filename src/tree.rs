//! Compact JSON value tree that stores rectangular nested numeric arrays flat (8 bytes per number, regardless of
//! nesting) while supporting Python's `NaN`, `Infinity`, and `-Infinity` tokens via `serde_json`.
//!
//! Because `serde_json` rejects non-finite literals, a streaming wrapper replaces them outside strings with a
//! space-padded empty object of identical byte length (e.g., `NaN` -> `{} `) so syntax error line/column positions
//! stay intact. A FIFO queue records whether each empty object encountered outside strings is a genuine `{}` or one
//! of the three non-finite tokens; `serde_json` visits empty objects in the same order and pops their meanings from
//! the queue. Streaming through an 8 KiB `BufReader` avoids copying the input text and keeps queue size bounded to
//! the lookahead buffer.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{BufReader, Read};

use serde::de::{DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor};

use crate::array::{cell_count, integer, Array, Numbers};
use crate::storage::ArrayRef;

/// A parsed JSON value.
///
/// Rectangular nested lists of numbers are collapsed into a single `Array` (`Int` if all elements are exact `i64`s or
/// empty, otherwise `Float`; `[]` becomes shape `[0]`). Non-rectangular or non-numeric lists stay as `List`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Null,
    Bool(bool),
    Int(i64),
    /// A float, an integer outside `i64` range, or a non-finite literal (`NaN`, `Infinity`, `-Infinity`).
    Float(f64),
    Str(String),
    /// Boxed to keep `size_of::<Node>() <= 32`.
    Array(Box<Array>),
    List(Vec<Node>),
    Map(BTreeMap<String, Node>),
}

const _: () = assert!(std::mem::size_of::<Node>() <= 32);

impl Node {
    /// Returns a human-readable type label for error messages.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Node::Null => "null",
            Node::Bool(_) => "a boolean",
            Node::Int(_) | Node::Float(_) => "a number",
            Node::Str(_) => "a string",
            Node::Array(_) | Node::List(_) => "a list",
            Node::Map(_) => "an object",
        }
    }

    /// Consumes a list or array into an iterator over its top-level elements; returns non-list nodes unchanged.
    pub(crate) fn into_elements(self) -> Result<Box<dyn ExactSizeIterator<Item = Node>>, Node> {
        match self {
            Node::List(list) => Ok(Box::new(list.into_iter())),
            Node::Array(array) => Ok(Box::new(array.into_elements())),
            other => Err(other),
        }
    }
}

impl Array {
    /// Splits this array along its first axis (which must exist) into scalar nodes or lower-dimensional sub-arrays.
    fn into_elements(self) -> impl ExactSizeIterator<Item = Node> {
        let shape = self.shape[1..].to_vec();
        let size = cell_count(&shape);
        (0..self.shape[0]).map(move |k| match (&self.numbers, shape.is_empty()) {
            (Numbers::Int(v), true) => Node::Int(v[k]),
            (Numbers::Float(v), true) => Node::Float(v[k]),
            (numbers, false) => {
                let range = k * size..(k + 1) * size;
                let numbers = match numbers {
                    Numbers::Int(v) => Numbers::Int(v[range].to_vec()),
                    Numbers::Float(v) => Numbers::Float(v[range].to_vec()),
                };
                let shape = shape.clone();
                Node::Array(Box::new(Array { shape, numbers }))
            }
        })
    }
}

/// Formats scalars as JSON literals and composite values by their [`Node::kind`].
impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Node::Null => f.write_str("null"),
            Node::Bool(b) => write!(f, "{b}"),
            Node::Int(i) => write!(f, "{i}"),
            Node::Float(x) if x.is_nan() => f.write_str("NaN"),
            Node::Float(x) if x.is_infinite() => {
                f.write_str(if *x > 0.0 { "Infinity" } else { "-Infinity" })
            }
            Node::Float(x) => write!(f, "{x:?}"),
            Node::Str(s) => write!(f, "{s:?}"),
            other => f.write_str(other.kind()),
        }
    }
}

/// Meaning of an empty `{}` object encountered in the byte stream fed to `serde_json`.
#[derive(Clone, Copy)]
enum Empty {
    Object,
    NaN,
    Infinity,
    NegInfinity,
}

const WORDS: [(&[u8], Empty); 3] = [
    (b"NaN", Empty::NaN),
    (b"-Infinity", Empty::NegInfinity),
    (b"Infinity", Empty::Infinity),
];

/// Parses JSON text, allowing Python's `NaN`, `Infinity`, and `-Infinity` outside strings.
pub(crate) fn parse(text: &str) -> serde_json::Result<Node> {
    fn read<'a, R: serde_json::de::Read<'a>>(
        mut de: serde_json::Deserializer<R>,
        empties: &RefCell<VecDeque<Empty>>,
    ) -> serde_json::Result<Node> {
        let node = Seed { empties }.deserialize(&mut de)?;
        de.end()?;
        Ok(node)
    }
    let empties = RefCell::new(VecDeque::new());
    if !text.contains("NaN") && !text.contains("Infinity") {
        // Skip the substitution wrapper when no non-finite tokens appear; `from_str` is faster.
        return read(serde_json::Deserializer::from_str(text), &empties);
    }
    let reader = Replace {
        bytes: text.as_bytes(),
        i: 0,
        in_string: false,
        escaped: false,
        word: 0..0,
        empties: &empties,
    };
    let reader = BufReader::with_capacity(8192, reader);
    read(serde_json::Deserializer::from_reader(reader), &empties)
}

/// Streaming reader that substitutes `NaN`/`Infinity`/`-Infinity` outside strings with `{}` placeholders and queues
/// each empty object's true meaning.
struct Replace<'a> {
    bytes: &'a [u8],
    i: usize,
    in_string: bool,
    /// True immediately after an unescaped backslash inside a string.
    escaped: bool,
    /// Byte span of the non-finite token currently being replaced.
    word: std::ops::Range<usize>,
    empties: &'a RefCell<VecDeque<Empty>>,
}

impl Read for Replace<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.bytes.len() - self.i);
        for out in &mut buf[..n] {
            *out = self.next_byte();
            self.i += 1;
        }
        Ok(n)
    }
}

impl Replace<'_> {
    /// Returns the transformed byte at `self.i` for `serde_json`.
    fn next_byte(&mut self) -> u8 {
        let (i, c) = (self.i, self.bytes[self.i]);
        if self.word.contains(&i) {
            return if i == self.word.start + 1 { b'}' } else { b' ' };
        }
        if self.in_string {
            match c {
                _ if self.escaped => self.escaped = false,
                b'\\' => self.escaped = true,
                b'"' => self.in_string = false,
                _ => {}
            }
            return c;
        }
        let rest = &self.bytes[i..];
        match c {
            b'"' => self.in_string = true,
            b'N' | b'I' | b'-' => {
                if let Some((word, empty)) = WORDS.iter().find(|(w, _)| rest.starts_with(w)) {
                    self.empties.borrow_mut().push_back(*empty);
                    self.word = i..i + word.len();
                    return b'{';
                }
            }
            b'{' if rest[1..]
                .iter()
                .find(|c| !matches!(c, b' ' | b'\t' | b'\n' | b'\r'))
                == Some(&b'}') =>
            {
                self.empties.borrow_mut().push_back(Empty::Object)
            }
            _ => {}
        }
        c
    }
}

#[derive(Clone, Copy)]
struct Seed<'a> {
    empties: &'a RefCell<VecDeque<Empty>>,
}

impl<'de> DeserializeSeed<'de> for Seed<'_> {
    type Value = Node;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Node, D::Error> {
        deserializer.deserialize_any(self)
    }
}

/// Accumulates elements of a JSON list while all elements share a single numeric shape (`[]` for scalars).
struct Rows {
    count: usize,
    shape: Vec<usize>,
    numbers: Numbers,
    /// True if any float is non-integral or outside `i64` range.
    fraction: bool,
    /// True if any float is `-0.0` (which cannot be represented as `i64`).
    negative_zero: bool,
    /// True if any integer exceeds `2^53` and cannot be represented exactly in `f64`.
    inexact: bool,
}

impl Rows {
    fn new() -> Self {
        Rows {
            count: 0,
            shape: vec![],
            numbers: Numbers::Int(vec![]),
            fraction: false,
            negative_zero: false,
            inexact: false,
        }
    }

    /// Appends `element` if it is a number or array matching the current element shape; returns `false` otherwise.
    fn push(&mut self, element: &Node) -> bool {
        let (shape, more): (&[usize], _) = match element {
            Node::Int(i) => (&[], ArrayRef::Int(std::slice::from_ref(i))),
            Node::Float(x) => (&[], ArrayRef::Float(std::slice::from_ref(x))),
            Node::Array(a) => (&a.shape, a.numbers.as_ref()),
            _ => return false,
        };
        if self.count == 0 {
            self.shape = shape.to_vec();
            if let ArrayRef::Float(_) = more {
                self.numbers = Numbers::Float(vec![]);
            }
        } else if self.shape != shape {
            return false;
        }
        self.count += 1;
        match more {
            ArrayRef::Int(more) => {
                self.inexact |= more.iter().any(|&i| (i as f64) as i128 != i as i128);
            }
            ArrayRef::Float(more) => {
                for x in more {
                    self.fraction |= integer(*x).is_none();
                    self.negative_zero |= x.to_bits() == (-0.0_f64).to_bits();
                }
            }
        }
        match (&mut self.numbers, more) {
            (Numbers::Int(numbers), ArrayRef::Int(more)) => numbers.extend_from_slice(more),
            (Numbers::Float(numbers), ArrayRef::Float(more)) => numbers.extend_from_slice(more),
            _ => self.push_mixed(more),
        }
        true
    }

    /// Merges elements of the opposite numeric representation (`Int` vs `Float`).
    ///
    /// Keeps exact `i64` storage when all values are exact integers (preserving `> 2^53` precision), except when
    /// `-0.0` is present and no integer would lose precision as `f64`; otherwise promotes to `f64`.
    fn push_mixed(&mut self, more: ArrayRef<'_>) {
        let numbers = std::mem::replace(&mut self.numbers, Numbers::Int(vec![]));
        self.numbers = if !self.fraction && (self.inexact || !self.negative_zero) {
            let mut all = match numbers {
                Numbers::Int(v) => v,
                Numbers::Float(v) => v.into_iter().map(|x| x as i64).collect(),
            };
            match more {
                ArrayRef::Int(v) => all.extend(v),
                ArrayRef::Float(v) => all.extend(v.iter().map(|&x| x as i64)),
            }
            Numbers::Int(all)
        } else {
            let mut all = numbers.into_f64();
            match more {
                ArrayRef::Int(v) => all.extend(v.iter().map(|&i| i as f64)),
                ArrayRef::Float(v) => all.extend(v),
            }
            Numbers::Float(all)
        };
    }

    fn into_array(self) -> Array {
        Array {
            shape: [&[self.count], self.shape.as_slice()].concat(),
            numbers: self.numbers,
        }
    }
}

impl<'de> Visitor<'de> for Seed<'_> {
    type Value = Node;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, b: bool) -> Result<Node, E> {
        Ok(Node::Bool(b))
    }

    fn visit_i64<E>(self, i: i64) -> Result<Node, E> {
        Ok(Node::Int(i))
    }

    fn visit_u64<E>(self, u: u64) -> Result<Node, E> {
        Ok(i64::try_from(u).map_or(Node::Float(u as f64), Node::Int))
    }

    fn visit_f64<E>(self, x: f64) -> Result<Node, E> {
        Ok(Node::Float(x))
    }

    fn visit_str<E>(self, s: &str) -> Result<Node, E> {
        Ok(Node::Str(s.to_owned()))
    }

    fn visit_string<E>(self, s: String) -> Result<Node, E> {
        Ok(Node::Str(s))
    }

    fn visit_unit<E>(self) -> Result<Node, E> {
        Ok(Node::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Node, A::Error> {
        let mut rows = Rows::new();
        while let Some(node) = seq.next_element_seed(self)? {
            if !rows.push(&node) {
                let mut list: Vec<Node> = rows.into_array().into_elements().collect();
                list.push(node);
                while let Some(node) = seq.next_element_seed(self)? {
                    list.push(node);
                }
                return Ok(Node::List(list));
            }
        }
        Ok(Node::Array(Box::new(rows.into_array())))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Node, A::Error> {
        let mut map = BTreeMap::new();
        while let Some(key) = entries.next_key::<String>()? {
            map.insert(key, entries.next_value_seed(self)?);
        }
        if map.is_empty() {
            return match self.empties.borrow_mut().pop_front() {
                // Fast path (`from_str`, no non-finite tokens) leaves the queue empty.
                Some(Empty::Object) | None => Ok(Node::Map(map)),
                Some(Empty::NaN) => Ok(Node::Float(f64::NAN)),
                Some(Empty::Infinity) => Ok(Node::Float(f64::INFINITY)),
                Some(Empty::NegInfinity) => Ok(Node::Float(f64::NEG_INFINITY)),
            };
        }
        // When another workspace crate enables `serde_json/arbitrary_precision`, Cargo feature unification makes
        // `serde_json` pass every JSON number to `deserialize_any` as a single-entry map containing its raw text.
        match map.get("$serde_json::private::Number") {
            Some(Node::Str(raw)) if map.len() == 1 => number(raw).map_err(A::Error::custom),
            _ => Ok(Node::Map(map)),
        }
    }
}

/// Parses a raw JSON number token identically to `serde_json` with `float_roundtrip`: exact `i64` if it has no
/// fraction/exponent (and is not `-0`), otherwise the nearest finite `f64`.
fn number(raw: &str) -> Result<Node, &'static str> {
    if raw != "-0" {
        if let Ok(i) = raw.parse::<i64>() {
            return Ok(Node::Int(i));
        }
    }
    match raw.parse::<f64>() {
        Ok(x) if x.is_finite() => Ok(Node::Float(x)),
        _ => Err("number out of range"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_precision_number_token_decodes_like_native_numbers() {
        // Simulates what `serde_json/arbitrary_precision` sends through `visit_map`.
        let node = parse(
            r#"[
                {"$serde_json::private::Number": "42"},
                {"$serde_json::private::Number": "-7"},
                {"$serde_json::private::Number": "9007199254740993"}
            ]"#,
        )
        .unwrap();
        assert_eq!(
            node,
            Node::Array(Box::new(Array {
                shape: vec![3],
                numbers: Numbers::Int(vec![42, -7, 9_007_199_254_740_993]),
            }))
        );

        let neg_zero = parse(r#"{"$serde_json::private::Number": "-0"}"#).unwrap();
        match neg_zero {
            Node::Float(x) => assert_eq!(x.to_bits(), (-0.0_f64).to_bits()),
            other => panic!("expected -0.0, got {other:?}"),
        }

        let float = parse(r#"{"$serde_json::private::Number": "0.1"}"#).unwrap();
        assert_eq!(float, Node::Float(0.1));

        let big_u64 = parse(r#"{"$serde_json::private::Number": "18446744073709551615"}"#).unwrap();
        assert_eq!(big_u64, Node::Float(u64::MAX as f64));

        assert!(parse(r#"{"$serde_json::private::Number": "1e500"}"#).is_err());

        // Multi-key objects keep normal map semantics.
        let obj = parse(r#"{"$serde_json::private::Number": "1", "other": 2}"#).unwrap();
        assert!(matches!(obj, Node::Map(m) if m.len() == 2));
    }
}
