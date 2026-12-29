//! JSON text read into a tree whose rectangular nested lists of numbers are each one array (8 bytes a number,
//! whatever the nesting), with Python's `NaN`, `Infinity` and `-Infinity` read as numbers. `serde_json` parses the
//! text; this module only chooses what it builds.
//!
//! `serde_json` refuses the three words, so they are replaced, outside strings, by an empty object padded with
//! spaces to the same length (`NaN` by `{} `), which keeps the line and column of a later syntax error. A file can
//! hold empty objects of its own, so the replacement notes, in the order of the text, what every empty object
//! outside strings stands for: an object of the file, or one of the words. `serde_json` meets the empty objects in
//! the same order, and each takes its meaning from the front of that queue. The replacement is made while
//! `serde_json` reads, through a buffered reader, so the text is not copied and the queue holds no more than the
//! empty objects of the buffer (8 KiB) ahead of the parser: a valid file is read exactly, and a non-finite number
//! costs what any number costs.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{BufReader, Read};

use serde::de::{DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor};

use crate::array::{integer, Array, Numbers};
use crate::storage::ArrayRef;

/// A JSON value. Nested lists of numbers that are rectangular (every list at a depth of the same length, the
/// numbers all at the same depth) are one `Array`, of integers if all are integers (or none is there), otherwise
/// of floating-point numbers; an empty list is an `Array` of shape `[0]`. Any other list is `List`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Node {
    Null,
    Bool(bool),
    Int(i64),
    /// A number with a fraction or exponent, an integer beyond `i64`, or one of Python's non-finite words.
    Float(f64),
    Str(String),
    /// Boxed, so that a node is at most 32 bytes.
    Array(Box<Array>),
    List(Vec<Node>),
    Map(BTreeMap<String, Node>),
}

const _: () = assert!(std::mem::size_of::<Node>() <= 32);

impl Node {
    /// What the value is, for error messages.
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

    /// The elements of a list; any other value is given back.
    pub(crate) fn into_elements(self) -> Result<Box<dyn ExactSizeIterator<Item = Node>>, Node> {
        match self {
            Node::List(list) => Ok(Box::new(list.into_iter())),
            Node::Array(array) => Ok(Box::new(array.into_elements())),
            other => Err(other),
        }
    }
}

impl Array {
    /// The elements along the first axis, of which there must be one: numbers, or arrays of the other axes.
    fn into_elements(self) -> impl ExactSizeIterator<Item = Node> {
        let shape = self.shape[1..].to_vec();
        let size: usize = shape.iter().product();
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

/// A scalar as JSON shows it, anything else by its kind.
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

/// What an empty object of the text given to `serde_json` stands for.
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

/// Parses JSON text that may hold `NaN`, `Infinity` and `-Infinity` outside strings.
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
        // Nothing to replace, and `serde_json` is faster on the text itself.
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

/// The text with the non-finite words replaced outside strings, noting what each empty object stands for.
struct Replace<'a> {
    bytes: &'a [u8],
    i: usize,
    in_string: bool,
    /// After a backslash in a string.
    escaped: bool,
    /// The word being replaced.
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
    /// The byte at `i` as `serde_json` is to read it.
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

/// A list while its elements all have one shape (`[]` for numbers): how many there are, and their numbers.
struct Rows {
    count: usize,
    shape: Vec<usize>,
    numbers: Numbers,
    /// Some number is not an integer, or not one of `i64`.
    fraction: bool,
    /// Some number is `-0.0`, which no integer is.
    negative_zero: bool,
    /// Some integer is beyond 2^53 and not a number `f64` holds.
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

    /// Adds an element, unless it is not a number or array of the shape of those before.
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

    /// Adds numbers of the other kind than those before. All become integers when each of them is one, so that none
    /// is rounded, but for the sake of a `-0.0` only if some would be; otherwise they become floating-point numbers.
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
                // A text without words to replace has none noted.
                Some(Empty::Object) | None => Ok(Node::Map(map)),
                Some(Empty::NaN) => Ok(Node::Float(f64::NAN)),
                Some(Empty::Infinity) => Ok(Node::Float(f64::INFINITY)),
                Some(Empty::NegInfinity) => Ok(Node::Float(f64::NEG_INFINITY)),
            };
        }
        // When another crate in the workspace enables `serde_json/arbitrary_precision`, Cargo feature unification
        // makes `serde_json` give every JSON number to `deserialize_any` as this map of one entry, its text.
        match map.get("$serde_json::private::Number") {
            Some(Node::Str(raw)) if map.len() == 1 => number(raw).map_err(A::Error::custom),
            _ => Ok(Node::Map(map)),
        }
    }
}

/// The text of a JSON number, read as `serde_json` reads it with `float_roundtrip`: without a fraction or exponent
/// (and not `-0`) an integer if it fits `i64`, otherwise the nearest `f64`, which must be finite.
fn number(raw: &str) -> Result<Node, &'static str> {
    match (raw.parse::<i64>(), raw.parse::<f64>()) {
        (Ok(i), _) if raw != "-0" => Ok(Node::Int(i)),
        (_, Ok(x)) if x.is_finite() => Ok(Node::Float(x)),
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
