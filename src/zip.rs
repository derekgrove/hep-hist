//! The zip form: per histogram `name`, an entry `name.json` holding the histogram as JSON with each array replaced
//! by the path of an entry of `.npy` data, as `uhi.io.zip.write` lays it out: `name_storage_values.npy` (one per
//! storage array, plus `name_storage_index.npy` when sparse), `name_axis_0_edges.npy` (the edges of a variable
//! axis). Categories stay inline, as uhi keeps them. A name may hold `/` (`run1/h` is the entry `run1/h.json`).
//!
//! Entries are written stored (uncompressed) by default, as Python's `zipfile.ZipFile(path, "w")` writes them and
//! the `uhi` command does, and dated 1980-01-01 so that the same histograms give the same bytes. [`write_with`] and
//! [`write_file_with`] accept [`WriteOptions`] to enable pure-Rust Deflate compression (`zlib-rs`) or sparse
//! storage encoding.
//!
//! Both stored and Deflate-compressed entries are read, with CRC32 checksum verification and streaming
//! decompression bounds (default [`DEFAULT_MAX_DECOMPRESSED_BYTES`], configurable via
//! [`ZipReader::with_max_decompressed_bytes`]). Other compression methods are refused with [`Error::Unsupported`]
//! naming the entry and method. Use [`ZipReader`], [`names`], [`read_one`] or [`read_file_one`] to inspect an
//! archive or decode selected histograms without touching the rest.
//!
//! ```
//! use std::io::Cursor;
//! use hep_hist::{zip, Axis, Histogram, Storage};
//!
//! let h = Histogram::new(vec![Axis::variable([0.0, 1.0, 3.0])], Storage::Weighted { values: vec![0.0, 2.0, 1.5, 0.0], variances: vec![0.0, 4.0, 1.25, 0.0] })?;
//! let bytes = zip::write(Cursor::new(Vec::new()), [("signal", &h)])?.into_inner();
//! let read = zip::read(Cursor::new(bytes))?;
//! assert_eq!(read["signal"], h);
//! # Ok::<(), hep_hist::Error>(())
//! ```

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::{BufReader, Cursor, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;

use ::zip::write::SimpleFileOptions;
use ::zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::error::{invalid, Error, Result};
use crate::histogram::{Histogram, MAX_CELLS};
use crate::json::{self, Source};
use crate::npy;
use crate::tree;

/// Default maximum cumulative decompressed bytes read by a [`ZipReader`] (2 GiB, matching `MAX_CELLS * 8`).
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum upfront buffer pre-allocation per zip entry (64 KiB) so a lying header on a short or truncated stream
/// cannot trigger an out-of-memory allocation before streaming begins.
const MAX_PREALLOC: u64 = 64 * 1024;

/// Compression method for entries written to a zip archive.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Compression {
    /// Store entries uncompressed (default; matches `uhi` and `zipfile.ZipFile(path, "w")`).
    #[default]
    Stored,
    /// Compress entries with Deflate (pure Rust via `zlib-rs`).
    Deflated,
}

/// Options for writing a zip archive with [`write_with`] or [`write_file_with`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteOptions {
    pub compression: Compression,
    pub sparse: bool,
}

impl WriteOptions {
    /// Default options: [`Compression::Stored`], dense storage.
    pub const fn new() -> Self {
        Self {
            compression: Compression::Stored,
            sparse: false,
        }
    }

    /// Sets the entry compression method.
    pub const fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }

    /// Enables or disables sparse storage encoding (matching `uhi.io.to_sparse`).
    pub const fn with_sparse(mut self, sparse: bool) -> Self {
        self.sparse = sparse;
        self
    }
}

/// Writes the histograms into a new zip archive with default options (stored, dense) and returns the writer. Names
/// must be unique, not empty and not `uhi_schema`.
pub fn write<'a, W: Write + Seek, N: AsRef<str>>(
    writer: W,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<W> {
    write_with(writer, histograms, &WriteOptions::default())
}

/// Writes the histograms into a new zip archive using `options` and returns the writer. Names must be unique, not
/// empty and not `uhi_schema`.
pub fn write_with<'a, W: Write + Seek, N: AsRef<str>>(
    writer: W,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<W> {
    let method = match options.compression {
        Compression::Stored => CompressionMethod::Stored,
        Compression::Deflated => CompressionMethod::Deflated,
    };
    let mut zip = ZipWriter::new(writer);
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        json::check_name(name, &mut names)?;
        h.validate()
            .map_err(|e| e.within(&format!("{name}.json:")))?;
        let mut entries = Vec::new();
        let mut text = String::new();
        json::write_histogram(
            &mut text,
            h,
            options.sparse,
            &mut |out, axis, key, shape, array| {
                let path = match axis {
                    Some(i) => format!("{name}_axis_{i}_{key}.npy"),
                    None => format!("{name}_storage_{key}.npy"),
                };
                json::push_string(out, &path);
                entries.push((path, npy::write(shape, array)));
            },
        );
        entries.push((format!("{name}.json"), text.into_bytes()));
        for (path, bytes) in entries {
            let file_options = SimpleFileOptions::default()
                .compression_method(method)
                .large_file(bytes.len() >= u32::MAX as usize);
            zip.start_file(path, file_options)?;
            zip.write_all(&bytes)?;
        }
    }
    Ok(zip.finish()?)
}

/// Writes the histograms into a new zip file at `path` (replacing a file there) with default options.
pub fn write_file<'a, N: AsRef<str>>(
    path: impl AsRef<Path>,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
) -> Result<()> {
    write_file_with(path, histograms, &WriteOptions::default())
}

/// Writes the histograms into a new zip file at `path` (replacing a file there) using `options`.
pub fn write_file_with<'a, N: AsRef<str>>(
    path: impl AsRef<Path>,
    histograms: impl IntoIterator<Item = (N, &'a Histogram)>,
    options: &WriteOptions,
) -> Result<()> {
    let file = std::fs::File::create(path)?;
    write_with(std::io::BufWriter::new(file), histograms, options)?.flush()?;
    Ok(())
}

/// Reads every histogram of a zip archive: each entry whose name ends in `.json`, by the name before `.json`, as
/// `uhi validate` and `uhi add` find them. An array may be inline in the JSON or the path of a `.npy` entry; each
/// `.npy` entry is read once at most (a second reference to the same one is refused), and cumulative decompressed
/// bytes are capped at [`DEFAULT_MAX_DECOMPRESSED_BYTES`].
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn read<R: Read + Seek>(reader: R) -> Result<BTreeMap<String, Histogram>> {
    ZipReader::new(reader)?.read_all()
}

/// Reads every histogram of the zip file at `path`. As [`read`], sparse storages can make it allocate up to 2 GiB.
pub fn read_file(path: impl AsRef<Path>) -> Result<BTreeMap<String, Histogram>> {
    ZipReader::open(path)?.read_all()
}

/// Returns the validated histogram names in a zip archive, in archive order, without reading any histogram payloads.
pub fn names<R: Read + Seek>(reader: R) -> Result<Vec<String>> {
    Ok(ZipReader::new(reader)?.names)
}

/// Reads a single named histogram from a zip archive without decoding its siblings.
pub fn read_one<R: Read + Seek>(reader: R, name: &str) -> Result<Histogram> {
    ZipReader::new(reader)?.read(name)
}

/// Reads a single named histogram from the zip file at `path` without decoding its siblings.
pub fn read_file_one(path: impl AsRef<Path>, name: &str) -> Result<Histogram> {
    ZipReader::open(path)?.read(name)
}

/// Random-access reader for a UHI zip archive.
///
/// Opening a `ZipReader` validates the archive's `.json` entry names (refusing empty names, `uhi_schema.json`, and
/// duplicate `.json` entries) without decompressing any entry payloads. Individual histograms can then be decoded
/// selectively with [`read`](ZipReader::read) or all at once with [`read_all`](ZipReader::read_all), enforcing CRC32
/// verification and a cumulative decompressed-byte limit (default [`DEFAULT_MAX_DECOMPRESSED_BYTES`]).
pub struct ZipReader<R> {
    zip: ZipArchive<R>,
    length: u64,
    names: Vec<String>,
    max_decompressed_bytes: u64,
    bytes_read: u64,
}

impl<R> fmt::Debug for ZipReader<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZipReader")
            .field("names", &self.names)
            .field("bytes_read", &self.bytes_read)
            .field("max_decompressed_bytes", &self.max_decompressed_bytes)
            .finish()
    }
}

impl ZipReader<BufReader<std::fs::File>> {
    /// Opens the zip file at `path` for selective or full reading.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(BufReader::new(std::fs::File::open(path)?))
    }
}

impl<R: Read + Seek> ZipReader<R> {
    /// Opens a zip archive from `reader` and validates its `.json` entry names.
    pub fn new(mut reader: R) -> Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        let end = end_record(&mut reader, length)?;
        reader.rewind()?;
        let mut zip = ZipArchive::new(reader)?;
        // Of several entries of one name, ZipArchive keeps the last without a word. None was dropped when it has as
        // many as the archive's end record counts; that this is the record it went by, the start of the central
        // directory tells. Otherwise the names in the directory are gone through, to refuse a repeated `.json`.
        let directory = zip.central_directory_start();
        let counted = end.is_some_and(|(entries, start)| {
            zip.comment().is_empty()
                && zip.zip64_comment().is_none()
                && start.checked_add(zip.offset()) == Some(directory)
                && entries == zip.len() as u64
        });
        if !counted {
            let mut reader = zip.into_inner();
            check_json_names_unique(&mut reader, directory)?;
            reader.rewind()?;
            zip = ZipArchive::new(reader)?;
        }
        let mut names = Vec::new();
        let mut seen = HashSet::new();
        for entry in zip.file_names() {
            if let Some(name) = entry.strip_suffix(".json") {
                json::check_name(name, &mut seen).map_err(|e| e.within(entry))?;
                names.push(name.to_string());
            }
        }
        Ok(ZipReader {
            zip,
            length,
            names,
            max_decompressed_bytes: DEFAULT_MAX_DECOMPRESSED_BYTES,
            bytes_read: 0,
        })
    }

    /// Sets the cumulative decompressed-byte limit for entries read through this `ZipReader` (default
    /// [`DEFAULT_MAX_DECOMPRESSED_BYTES`]).
    pub fn with_max_decompressed_bytes(mut self, max_bytes: u64) -> Self {
        self.max_decompressed_bytes = max_bytes;
        self
    }

    /// Validated histogram names in the archive, in archive order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Whether the archive contains a histogram named `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.zip.index_for_name(&format!("{name}.json")).is_some()
    }

    /// Decodes only the histogram named `name` and its referenced `.npy` entries, enforcing per-histogram `.npy`
    /// uniqueness, sparse-storage budget, CRC32 verification, and the decompressed-byte limit.
    pub fn read(&mut self, name: &str) -> Result<Histogram> {
        if !self.contains(name) {
            return Err(invalid(
                "",
                format!("the zip file has no histogram {name:?}"),
            ));
        }
        self.read_histogram(name, &mut HashSet::new(), &mut { MAX_CELLS })
    }

    /// Decodes every histogram in the archive, enforcing archive-wide `.npy` uniqueness, sparse-storage budget,
    /// CRC32 verification, and the cumulative decompressed-byte limit.
    pub fn read_all(&mut self) -> Result<BTreeMap<String, Histogram>> {
        let (mut loaded, mut budget) = (HashSet::new(), MAX_CELLS);
        let names = self.names.clone().into_iter();
        names
            .map(|name| {
                let h = self.read_histogram(&name, &mut loaded, &mut budget)?;
                Ok((name, h))
            })
            .collect()
    }

    /// One histogram, given the `.npy` entries `loaded` before it and the numbers that sparse storages may still
    /// fill in.
    fn read_histogram(
        &mut self,
        name: &str,
        loaded: &mut HashSet<String>,
        budget: &mut usize,
    ) -> Result<Histogram> {
        let entry = format!("{name}.json");
        let text = String::from_utf8(self.entry(&entry, &entry)?)
            .map_err(|_| invalid(&entry, "the JSON entry is not UTF-8 text"))?;
        let value = tree::parse(&text).map_err(|e| invalid(&entry, format!("JSON syntax: {e}")))?;
        let load = &mut |path: &str, at: &str| {
            if !loaded.insert(path.to_string()) {
                let reason = format!("the zip entry {path:?} is the array of an earlier key too");
                return Err(invalid(at, reason));
            }
            npy::read(&self.entry(path, at)?, &format!("{at} ({path})"))
        };
        let flat = false;
        json::histogram(
            value,
            &format!("{entry}:"),
            &mut Source { load, flat, budget },
        )
    }

    /// Reads one stored or deflated entry, verifying its CRC32 checksum and enforcing streaming decompression bounds.
    fn entry(&mut self, name: &str, at: &str) -> Result<Vec<u8>> {
        let Some(index) = self.zip.index_for_name(name) else {
            return Err(invalid(at, format!("the zip file has no entry {name:?}")));
        };
        let bad = |what: String| invalid(at, format!("the zip entry {name:?} {what}"));
        // Raw, the entry's compression method can be checked before opening the decoding reader.
        let method = self.zip.by_index_raw(index)?.compression();
        if !matches!(
            method,
            CompressionMethod::Stored | CompressionMethod::Deflated
        ) {
            return Err(Error::Unsupported(format!(
                "zip entry {name:?} is compressed ({}); hep-hist reads stored and deflated entries",
                method_label(method)
            )));
        }
        let mut file = self.zip.by_index(index)?;
        let (declared, compressed, length) = (file.size(), file.compressed_size(), self.length);
        if method == CompressionMethod::Stored && declared > length {
            return Err(bad(format!(
                "claims {declared} bytes in an archive of {length}"
            )));
        }
        if compressed > length {
            return Err(bad(format!(
                "claims {compressed} compressed bytes in an archive of {length}"
            )));
        }
        let limit = self.max_decompressed_bytes;
        let remaining = limit.saturating_sub(self.bytes_read);
        if declared > remaining {
            return Err(bad(format!(
                "claims {declared} bytes, exceeding the remaining decompressed-byte limit of {remaining} (max {limit})"
            )));
        }
        // Up to one byte more than declared: at the end of the entry the zip crate verifies its checksum, and the
        // extra byte of one that goes on tells that its header lies.
        let mut bytes = Vec::with_capacity(declared.min(MAX_PREALLOC) as usize);
        let read = (&mut file)
            .take(declared.saturating_add(1))
            .read_to_end(&mut bytes);
        let size = bytes.len() as u64;
        self.bytes_read = self.bytes_read.saturating_add(size);
        read.map_err(|e| match e.kind() {
            ErrorKind::InvalidData | ErrorKind::InvalidInput | ErrorKind::UnexpectedEof => {
                bad(format!("is corrupt: {e}"))
            }
            _ => Error::Io(e),
        })?;
        if size < declared {
            return Err(bad(format!("holds {size} of its {declared} bytes")));
        }
        if size > declared {
            return Err(bad(format!(
                "yields more than its declared {declared} bytes"
            )));
        }
        Ok(bytes)
    }
}

/// What an entry that this crate does not read is compressed with.
fn method_label(method: CompressionMethod) -> String {
    let known = match method {
        CompressionMethod::DEFLATE64 => "Deflate64, method 9",
        CompressionMethod::BZIP2 => "bzip2, method 12",
        CompressionMethod::LZMA => "LZMA, method 14",
        CompressionMethod::ZSTD => "Zstandard, method 93",
        CompressionMethod::XZ => "XZ, method 95",
        CompressionMethod::AES => "AES encryption, method 99",
        other => return format!("{other:?}"),
    };
    known.into()
}

/// The number of entries and the start of the central directory (counted from the start of the archive) that the end
/// record of a plain archive gives: one without a comment, which would follow the record, and without ZIP64, whose
/// numbers do not fit in it.
fn end_record<R: Read + Seek>(reader: &mut R, length: u64) -> Result<Option<(u64, u64)>> {
    let mut end = [0; 22];
    if length < end.len() as u64 {
        return Ok(None);
    }
    reader.seek(SeekFrom::End(-(end.len() as i64)))?;
    reader.read_exact(&mut end)?;
    let &[b'P', b'K', 5, 6, _, _, _, _, a, b, c, d, _, _, _, _, s0, s1, s2, s3, 0, 0] = &end else {
        return Ok(None);
    };
    let (on_this_disk, entries) = (u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d]));
    let start = u32::from_le_bytes([s0, s1, s2, s3]);
    let plain = on_this_disk == entries && entries != u16::MAX && start != u32::MAX;
    Ok(plain.then_some((entries.into(), start.into())))
}

/// Refuses an archive with two entries of one `.json` name, going through its central directory from `start`.
fn check_json_names_unique<R: Read + Seek>(reader: &mut R, start: u64) -> Result<()> {
    const HEADER: usize = 46;
    reader.seek(SeekFrom::Start(start))?;
    let mut reader = BufReader::new(reader);
    let mut seen = HashSet::new();
    loop {
        let mut record = Vec::new();
        (&mut reader).take(HEADER as u64).read_to_end(&mut record)?;
        if record.len() < HEADER || !record.starts_with(b"PK\x01\x02") {
            return Ok(());
        }
        // The name, the extra fields and the comment follow, of these lengths.
        let length = |at: usize| u64::from(u16::from_le_bytes([record[at], record[at + 1]]));
        let rest = length(28) + length(30) + length(32);
        (&mut reader).take(rest).read_to_end(&mut record)?;
        // The zip crate has read the records that the archive counts: this one, which it cannot, is beyond them.
        let Ok(name) = entry_name(record) else {
            return Ok(());
        };
        if name.ends_with(".json") && !seen.insert(name.clone()) {
            let reason = format!("the zip entry {name:?} appears more than once");
            return Err(invalid(name, reason));
        }
    }
}

/// The name of an entry from its record in the central directory. How it is encoded (UTF-8, CP437, or a Unicode path
/// in an extra field) is the zip crate's to know: it reads an archive of nothing but this record.
fn entry_name(mut record: Vec<u8>) -> Result<String> {
    let size = record.len() as u32;
    record.extend_from_slice(b"PK\x05\x06\0\0\0\0\x01\0\x01\0");
    record.extend_from_slice(&size.to_le_bytes());
    record.extend_from_slice(&[0; 6]);
    let archive = ZipArchive::new(Cursor::new(record))?;
    let name = archive.name_for_index(0).unwrap_or_default();
    Ok(name.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axis::Axis;
    use crate::storage::Storage;

    #[test]
    fn eocd_fast_path_matches_normal_archives() {
        let h = Histogram::new(
            vec![Axis::regular(2, 0.0, 1.0)],
            Storage::Int {
                values: vec![0, 1, 2, 0],
            },
        )
        .unwrap();
        let bytes = write(Cursor::new(Vec::new()), [("h", &h)])
            .unwrap()
            .into_inner();
        let mut cursor = Cursor::new(&bytes);
        let len = bytes.len() as u64;
        let hint = end_record(&mut cursor, len).unwrap();
        let zip = ZipArchive::new(Cursor::new(&bytes)).unwrap();
        assert_eq!(
            hint,
            Some((zip.len() as u64, zip.central_directory_start()))
        );
    }

    /// A central directory record of this name, with these flags and extra fields.
    fn record(name: &[u8], flags: u16, extra: &[u8]) -> Vec<u8> {
        let mut record = vec![0; 46];
        record[..4].copy_from_slice(b"PK\x01\x02");
        record[8..10].copy_from_slice(&flags.to_le_bytes());
        record[28..30].copy_from_slice(&(name.len() as u16).to_le_bytes());
        record[30..32].copy_from_slice(&(extra.len() as u16).to_le_bytes());
        [&record, name, extra].concat()
    }

    #[test]
    fn entry_names_are_decoded_as_utf8_cp437_and_unicode_extra() {
        const UTF8: u16 = 1 << 11;
        let name = |raw: &[u8], flags, extra: &[u8]| entry_name(record(raw, flags, extra)).unwrap();
        assert_eq!(name(b"h.json", 0, &[]), "h.json");
        assert_eq!(
            name("caf\u{00e9}.json".as_bytes(), UTF8, &[]),
            "caf\u{00e9}.json"
        );
        // CP437 0x82 = 'é'
        assert_eq!(
            name(&[b'a', 0x82, b'.', b'j', b's', b'o', b'n'], 0, &[]),
            "a\u{00e9}.json"
        );
        // Info-ZIP Unicode Path Extra Field (0x7075): version 1, the CRC32 of the raw name, the name.
        let unicode = "unicod\u{00e9}.json";
        let mut extra = Vec::new();
        extra.extend_from_slice(&0x7075u16.to_le_bytes());
        extra.extend_from_slice(&((5 + unicode.len()) as u16).to_le_bytes());
        extra.push(1);
        extra.extend_from_slice(&0xcbf4_3926u32.to_le_bytes());
        extra.extend_from_slice(unicode.as_bytes());
        assert_eq!(name(b"123456789", 0, &extra), unicode);
    }
}
