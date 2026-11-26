//! UHI histograms in Rust: the Scikit-HEP Unified Histogram Interface serialization (`uhi_schema` 1, as uhi 1.2.1
//! specifies it), read and written in its JSON form ([`json`]) and its zip form ([`zip`]), so that histograms
//! pass between Rust and Python's `hist` and `boost-histogram` without ROOT files.
//!
//! A [`Histogram`] holds [`Axis`] values (regular, variable, string and integer categories, boolean, each with its
//! flow bins), a [`Storage`] (int, double, weighted, mean, weighted_mean, or empty) whose arrays hold every cell
//! flow bins included in row-major order, and the `metadata` and `writer_info` maps. With the `root` feature,
//! `root` converts hep-root's histograms and profiles into histograms, and one-dimensional histograms back into
//! hep-root's writer. No filling or arithmetic is offered.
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
