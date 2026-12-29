//! UHI histograms in Rust: the Scikit-HEP Unified Histogram Interface serialization (`uhi_schema` 1, as uhi 1.2.1
//! specifies it), read and written in its JSON form ([`json`]), its zip form ([`zip`]), and—with the `root`
//! feature—as Format 1.0 `ROOT::RNTuple` objects alongside conversions from and to ROOT's histograms and profiles
//! ([`hep-root`](https://crates.io/crates/hep-root) 0.8).
//!
//! A [`Histogram`] holds [`Axis`] values (regular, variable, string and integer categories, boolean, each with its
//! flow bins, builders, accessors and bin lookup), a [`Storage`] (int, double, weighted, mean, weighted_mean, or
//! empty) whose arrays hold every cell flow bins included in row-major order, and the `metadata` and `writer_info`
//! maps. Histograms with matching axes and storage types can be merged bin-by-bin ([`Histogram::add`],
//! [`Histogram::merge`], implementing `uhi.io.ops.add`) or projected onto any subset or permutation of axes
//! ([`Histogram::project`]); filling individual events is left to callers.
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
//! - Dense storages, edges, and categories: the numbers and strings stored in the file (8 bytes per number). A number
//!   takes at least 2 bytes in JSON text (a digit and a separator), so dense arrays take at most 4 bytes per byte of
//!   input text; in a `.npy` entry a number takes at least 1 byte, so at most 8 bytes per byte of entry (16 bytes while
//!   a Fortran-ordered array is transposed to C order).
//! - Sparse storages: the dense output arrays (`cells × arrays of the storage (1 to 4) × 8 bytes`), regardless of input
//!   file size. Sparse `int` values are validated on the compact sparse slice before allocating the dense `i64` array.
//!   All sparse storages in a single file may fill at most `MAX_CELLS` numbers combined (2 GiB), so a file of a few
//!   hundred bytes can trigger up to that much allocation. While unpacking a sparse storage, the reader also holds
//!   the parsed index and cell positions (16 bytes per filled cell for 1D, plus 8 bytes per additional axis) and a
//!   1-byte-per-cell bitmap to reject duplicate indices.
//! - Empty storages: no array data; only the storage type is kept (`Histogram::values` allocates zeros on demand).
//! - While parsing JSON text (before schema validation), the reader builds a compact value tree: each rectangular
//!   nested list of numbers is stored as a flat array of 8 bytes per number, and every other value (object, string, or
//!   non-rectangular list and its elements) takes at most 32 bytes per node plus its contents. For standard UHI files
//!   this matches the 4 bytes per byte of text above (up to 2x during vector growth); pathological non-UHI inputs mixing
//!   empty lists and numbers take at most 36 bytes per byte of text. The tree is freed once the histogram is built.
//! - Input text and compressed streams: `json::from_str` parses the caller's text without copying it (`NaN`, `Infinity`,
//!   and `-Infinity` are substituted on the fly when present); `zip::read` and [`zip::ZipReader`] decode one entry at a
//!   time with CRC32 verification, capping per-entry pre-allocation at 64 KiB, rejecting stored entries larger than the
//!   archive, and enforcing a cumulative decompressed-byte budget (default [`zip::DEFAULT_MAX_DECOMPRESSED_BYTES`],
//!   2 GiB, configurable via [`zip::ZipReader::with_max_decompressed_bytes`]) against zip bombs. The `zip` crate keeps
//!   an in-memory index of archive entries.
//! - RNTuple UHI readers (`root` feature) read each vector field at most once and enforce the same `MAX_AXES`,
//!   `MAX_CELLS`, and sparse fill-in limits.
//!
//! A histogram may have at most `MAX_AXES` (64) axes and `MAX_CELLS` (2^28) cells including flow bins, and no single
//! axis may exceed `MAX_CELLS` cells. A dense storage of `MAX_CELLS` cells can only be read from an input that actually
//! contains all of its numbers. Measured peak memory: reading a 16 MB JSON file containing one 1,000,000-cell
//! `weighted_mean` histogram peaks at 52 MB (whether variances are numeric or `NaN`), and a 74 MB file with 16–17
//! significant digits per number peaks at 110 MB.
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

/// Compiles and runs the examples in `README.md` as doctests (requires the `root` feature).
#[cfg(all(doctest, feature = "root"))]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
