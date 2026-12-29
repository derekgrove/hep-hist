//! UHI histograms in Rust: the Scikit-HEP Unified Histogram Interface serialization (`uhi_schema` 1, as uhi 1.2.1
//! specifies it), read and written in its JSON form ([`json`]), its zip form ([`zip`]), and—with the `root`
//! feature—as Format 1.0 `ROOT::RNTuple` objects alongside conversions from and to ROOT's histograms and profiles
//! ([`hep-root`](https://crates.io/crates/hep-root) 0.8).
//!
//! A [`Histogram`] holds [`Axis`] values (regular, variable, string and integer categories, boolean, each with its
//! flow bins, builders, accessors and bin lookup), a [`Storage`] (int, double, weighted, mean, weighted_mean, or
//! empty) whose arrays hold every cell flow bins included in row-major order, and the `metadata` and `writer_info`
//! maps. Histograms with matching axes and storage types can be merged bin-by-bin ([`Histogram::add`],
//! [`Histogram::merge`], implementing `uhi.io.ops.add`); filling individual events is left to callers.
//!
//! With the `root` feature, `root` converts hep-root's `TH1`–`TH3`, `TProfile`–`TProfile3D`, `THn*`, and
//! `THnSparse*` objects into histograms, writes histograms of one to three axes back into hep-root's writer (as
//! `TH1`–`TH3` or `TProfile`–`TProfile3D`), and reads and writes lossless UHI-in-RNTuple histograms matching
//! Python's `uhi.io.root` and `uhi.io.uproot`.
//!
//! # What reading allocates
//!
//! A file can make the reader allocate the following, and nothing else of a size the file chooses:
//!
//! - Dense storages, edges and categories: the numbers and strings the file holds, 8 bytes a number. A number takes
//!   at least 2 bytes of JSON text (a digit and a separator), so these arrays take at most 4 bytes per byte of text;
//!   in a `.npy` entry a number takes at least 1 byte, so at most 8 bytes per byte of the entry, and 16 while a
//!   Fortran-ordered array is copied into C order.
//! - Sparse storages: the dense arrays filled in from them, cells x arrays of the storage (1 to 4) x 8 bytes, whatever
//!   the size of the file. Sparse `int` values are validated on the compact sparse slice before the dense `i64` array
//!   is allocated. The sparse storages of one file together fill in at most `MAX_CELLS` numbers, 2 GiB: a file of a
//!   few hundred bytes can make the reader allocate that much. While one is filled in, its index and a position (16
//!   bytes for each filled cell on one axis, 8 more for each further axis) and one byte for each cell of the
//!   histogram, to find cells listed twice, are held too.
//! - Empty storages: nothing; the storage keeps its type only (`Histogram::values` makes zeros when asked).
//! - While a JSON text is parsed, before anything in it is checked, a tree of it: each rectangular nested list of
//!   numbers is one array of 8 bytes a number, and any other value (an object, a string, a list that is not
//!   rectangular and each element of it) a node of at most 32 bytes and its contents. For the files uhi and hep-hist
//!   write this is the 4 bytes per byte of text above (up to twice that while a list grows); the worst text found,
//!   lists of empty lists and numbers mixed, which no valid file holds, takes 36 bytes per byte of text. The tree is
//!   freed when the histogram is built.
//! - The text and compressed streams themselves: `json::from_str` reads the caller's text without copying it (`NaN`,
//!   `Infinity` and `-Infinity` are replaced while it is read); `zip::read` and [`zip::ZipReader`] read one entry at
//!   a time with CRC32 verification, capping per-entry pre-allocation at 64 KiB, refusing stored entries longer than
//!   the archive, and enforcing a streaming cumulative decompressed-bytes budget (default
//!   [`zip::DEFAULT_MAX_DECOMPRESSED_BYTES`], 2 GiB, configurable via
//!   [`zip::ZipReader::with_max_decompressed_bytes`]) to defend against zip bombs. The zip crate keeps an index of
//!   the archive's entries.
//! - RNTuple UHI readers (`root` feature) read each vector field at most once and enforce the same `MAX_AXES`,
//!   `MAX_CELLS`, and sparse fill-in limits.
//!
//! A histogram has at most `MAX_AXES` (64) axes and `MAX_CELLS` (2^28) cells, flow bins included, and no single axis
//! may exceed `MAX_CELLS` cells (flow included). A dense storage of `MAX_CELLS` cells is read only from a file that
//! holds all its numbers. Measured: a 16 MB JSON file of one `weighted_mean` histogram of 1,000,000 cells is read
//! with a peak of 52 MB, whether its variances are numbers or `NaN`; a 74 MB one whose numbers have 16 or 17
//! significant digits, with a peak of 110 MB.
#![forbid(unsafe_code)]

mod array;
pub mod axis;
pub mod error;
pub mod histogram;
pub mod json;
pub mod metadata;
mod npy;
#[cfg(feature = "root")]
pub mod root;
pub mod storage;
mod tree;
pub mod zip;

pub use axis::{Axis, AxisKind};
pub use error::{Error, Result};
pub use histogram::{Histogram, MAX_AXES, MAX_CELLS, WRITER};
pub use metadata::{Metadata, MetadataValue, WriterInfo};
pub use storage::{ArrayRef, Storage, StorageType};

/// The README's examples, compiled and run as tests (with the `root` feature, which one of them needs).
#[cfg(all(doctest, feature = "root"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
