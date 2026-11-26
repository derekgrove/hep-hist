//! JSON text read into a tree whose rectangular nested lists of numbers are each one array (8 bytes a number,
//! whatever the nesting), with Python's `NaN`, `Infinity` and `-Infinity` read as numbers. `serde_json` parses the text; this module only chooses what it
//! builds.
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

use crate::array::{Array, Numbers};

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
    /// Boxed, so that a node is 32 bytes.
    Array(Box<Array>),
    List(Vec<Node>),
    Map(BTreeMap<String, Node>),
}

const _: () = assert!(std::mem::size_of::<Node>() == 32);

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

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Node::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The number of elements of a list.
    pub(crate) fn list_len(&self) -> Option<usize> {
        match self {
            Node::Array(a) => Some(a.shape[0]),
            Node::List(v) => Some(v.len()),
            _ => None,
        }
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
            Node::Float(x) if x.is_infinite() => f.write_str(if *x > 0.0 { "Infinity" } else { "-Infinity" }),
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

const WORDS: [(&[u8], Empty); 3] = [(b"NaN", Empty::NaN), (b"-Infinity", Empty::NegInfinity), (b"Infinity", Empty::Infinity)];

/// Parses JSON text that may hold `NaN`, `Infinity` and `-Infinity` outside strings.
pub(crate) fn parse(text: &str) -> serde_json::Result<Node> {
    let empties = RefCell::new(VecDeque::new());
    let reader = Replace { bytes: text.as_bytes(), i: 0, in_string: false, escaped: false, word: 0..0, empties: &empties };
    let mut de = serde_json::Deserializer::from_reader(BufReader::with_capacity(8192, reader));
    let node = Seed { empties: &empties }.deserialize(&mut de)?;
    de.end()?;
    Ok(node)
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
            b'{' if rest[1..].iter().find(|c| !matches!(c, b' ' | b'\t' | b'\n' | b'\r')) == Some(&b'}') => {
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

/// The elements of a list so far: rectangular pieces of one shape (numbers have the shape `[]`), or anything.
enum Elements {
    None,
    Pieces { shape: Vec<usize>, count: usize, numbers: Numbers },
    List(Vec<Node>),
}

/// A number or a rectangular array as a shape and its numbers.
fn piece(node: Node) -> Result<(Vec<usize>, Numbers), Node> {
    match node {
        Node::Int(i) => Ok((vec![], Numbers::Int(vec![i]))),
        Node::Float(x) => Ok((vec![], Numbers::Float(vec![x]))),
        Node::Array(a) => Ok((a.shape, a.numbers)),
        other => Err(other),
    }
}

/// `more` after `numbers`, as floating-point numbers if either is.
fn append(numbers: &mut Numbers, more: Numbers) {
    match (&mut *numbers, more) {
        (Numbers::Int(a), Numbers::Int(b)) => a.extend(b),
        (Numbers::Float(a), Numbers::Float(b)) => a.extend(b),
        (Numbers::Float(a), Numbers::Int(b)) => a.extend(b.into_iter().map(|i| i as f64)),
        (Numbers::Int(a), Numbers::Float(b)) => {
            let mut v: Vec<f64> = a.iter().map(|&i| i as f64).collect();
            v.extend(b);
            *numbers = Numbers::Float(v);
        }
    }
}

/// `count` pieces of one shape as nodes again, when the list holding them turns out not to be rectangular.
fn split(shape: &[usize], count: usize, numbers: &Numbers) -> Vec<Node> {
    let size = match numbers {
        Numbers::Int(v) => v.len() / count,
        Numbers::Float(v) => v.len() / count,
    };
    (0..count)
        .map(|k| {
            let numbers = match numbers {
                Numbers::Int(v) => Numbers::Int(v[k * size..(k + 1) * size].to_vec()),
                Numbers::Float(v) => Numbers::Float(v[k * size..(k + 1) * size].to_vec()),
            };
            match (shape.is_empty(), numbers) {
                (true, Numbers::Int(v)) => Node::Int(v[0]),
                (true, Numbers::Float(v)) => Node::Float(v[0]),
                (false, numbers) => Node::Array(Box::new(Array { shape: shape.to_vec(), numbers })),
            }
        })
        .collect()
}

/// A node again from a piece.
fn unpiece(piece: Result<(Vec<usize>, Numbers), Node>) -> Node {
    match piece {
        Ok((shape, numbers)) => split(&shape, 1, &numbers).remove(0),
        Err(node) => node,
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
        let mut elements = Elements::None;
        while let Some(node) = seq.next_element_seed(self)? {
            elements = match (elements, piece(node)) {
                (Elements::None, Ok((shape, numbers))) => Elements::Pieces { shape, count: 1, numbers },
                (Elements::Pieces { shape, count, mut numbers }, Ok((s, more))) if s == shape => {
                    append(&mut numbers, more);
                    Elements::Pieces { shape, count: count + 1, numbers }
                }
                (Elements::Pieces { shape, count, numbers }, other) => {
                    let mut list = split(&shape, count, &numbers);
                    list.push(unpiece(other));
                    Elements::List(list)
                }
                (Elements::None, Err(node)) => Elements::List(vec![node]),
                (Elements::List(mut list), other) => {
                    list.push(unpiece(other));
                    Elements::List(list)
                }
            };
        }
        Ok(match elements {
            Elements::None => Node::Array(Box::new(Array { shape: vec![0], numbers: Numbers::Int(vec![]) })),
            Elements::Pieces { mut shape, count, numbers } => {
                shape.insert(0, count);
                Node::Array(Box::new(Array { shape, numbers }))
            }
            Elements::List(list) => Node::List(list),
        })
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Node, A::Error> {
        let Some(first) = map.next_key::<String>()? else {
            return match self.empties.borrow_mut().pop_front() {
                Some(Empty::Object) => Ok(Node::Map(BTreeMap::new())),
                Some(Empty::NaN) => Ok(Node::Float(f64::NAN)),
                Some(Empty::Infinity) => Ok(Node::Float(f64::INFINITY)),
                Some(Empty::NegInfinity) => Ok(Node::Float(f64::NEG_INFINITY)),
                None => Err(A::Error::custom("an empty object the scan for NaN did not see")),
            };
        };
        let mut out = BTreeMap::new();
        out.insert(first, map.next_value_seed(self)?);
        while let Some(key) = map.next_key::<String>()? {
            let value = map.next_value_seed(self)?;
            out.insert(key, value);
        }
        Ok(Node::Map(out))
    }
}
