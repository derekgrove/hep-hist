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
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use ::zip::write::SimpleFileOptions;
use ::zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::array::Array;
use crate::error::{invalid, Error, Result};
use crate::histogram::Histogram;
use crate::json::{self, ArraySink, Arrays, Budget};
use crate::npy;
use crate::storage::ArrayRef;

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
            .map_err(|e| json::prefixed(e, &format!("{name}.json:")))?;
        let mut entries = Vec::new();
        let mut text = String::new();
        json::write_histogram_sink(
            &mut text,
            h,
            &mut ZipSink {
                name,
                entries: &mut entries,
            },
            options.sparse,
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
    name_set: HashSet<String>,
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

impl ZipReader<std::io::BufReader<std::fs::File>> {
    /// Opens the zip file at `path` for selective or full reading.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(std::io::BufReader::new(std::fs::File::open(path)?))
    }
}

impl<R: Read + Seek> ZipReader<R> {
    /// Opens a zip archive from `reader` and validates its `.json` entry names.
    pub fn new(mut reader: R) -> Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        let eocd_hint = read_eocd_hint(&mut reader, length)?;
        reader.seek(SeekFrom::Start(0))?;
        let zip = ZipArchive::new(reader)?;
        // ZipArchive stores entries in an IndexMap keyed by filename, which silently overwrites duplicate names in
        // the central directory. If EOCD's entry count matches zip.len() (the fast path for normal archives), all
        // entry names are guaranteed unique; otherwise scan the central directory to refuse duplicate `.json` names.
        let proven_unique = eocd_hint.is_some_and(|(total_entries, rel_cd_offset)| {
            zip.comment().is_empty()
                && zip.zip64_comment().is_none()
                && rel_cd_offset.checked_add(zip.offset()) == Some(zip.central_directory_start())
                && total_entries == zip.len() as u64
        });
        let zip = if proven_unique {
            zip
        } else {
            let cd_start = zip.central_directory_start();
            let mut reader = zip.into_inner();
            check_central_directory_duplicate_json(&mut reader, cd_start, length)?;
            reader.seek(SeekFrom::Start(0))?;
            ZipArchive::new(reader)?
        };
        let mut names = Vec::new();
        let mut name_set = HashSet::new();
        for entry in zip.file_names() {
            let Some(name) = entry.strip_suffix(".json") else {
                continue;
            };
            json::check_name(name, &mut name_set).map_err(|e| json::prefixed(e, entry))?;
            names.push(name.to_string());
        }
        Ok(ZipReader {
            zip,
            length,
            names,
            name_set,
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
        self.name_set.contains(name)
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
        let mut loaded = HashSet::new();
        let mut budget = Budget::new();
        self.read_histogram(name, &mut loaded, &mut budget)
    }

    /// Decodes every histogram in the archive, enforcing archive-wide `.npy` uniqueness, sparse-storage budget,
    /// CRC32 verification, and the cumulative decompressed-byte limit.
    pub fn read_all(&mut self) -> Result<BTreeMap<String, Histogram>> {
        let mut loaded = HashSet::new();
        let mut budget = Budget::new();
        let mut out = BTreeMap::new();
        for i in 0..self.names.len() {
            let name = self.names[i].clone();
            let h = self.read_histogram(&name, &mut loaded, &mut budget)?;
            out.insert(name, h);
        }
        Ok(out)
    }

    fn read_histogram(
        &mut self,
        name: &str,
        loaded: &mut HashSet<String>,
        budget: &mut Budget,
    ) -> Result<Histogram> {
        let entry = format!("{name}.json");
        let text = self.entry(&entry, &entry)?;
        let text = String::from_utf8(text)
            .map_err(|_| invalid(&entry, "the JSON entry is not UTF-8 text"))?;
        let mut value = json::parse(&text).map_err(|e| match e {
            Error::Json(e) => invalid(&entry, format!("JSON syntax: {e}")),
            other => other,
        })?;
        let mut loader = Loader {
            reader: self,
            loaded,
        };
        json::histogram(&mut value, &format!("{entry}:"), &mut loader, budget)
    }

    /// Reads one stored or deflated entry, verifying its CRC32 checksum and enforcing streaming decompression bounds.
    fn entry(&mut self, name: &str, at: &str) -> Result<Vec<u8>> {
        let Some(index) = self.zip.index_for_name(name) else {
            return Err(invalid(at, format!("the zip file has no entry {name:?}")));
        };
        // Raw, the entry's compression method can be checked before opening the decoding reader.
        let method = {
            let raw = self.zip.by_index_raw(index)?;
            raw.compression()
        };
        match method {
            CompressionMethod::Stored | CompressionMethod::Deflated => {}
            other => {
                use CompressionMethod as M;
                let known = [
                    (M::DEFLATE64, "Deflate64, method 9"),
                    (M::BZIP2, "bzip2, method 12"),
                    (M::LZMA, "LZMA, method 14"),
                    (M::ZSTD, "Zstandard, method 93"),
                    (M::XZ, "XZ, method 95"),
                    (M::AES, "AES encryption, method 99"),
                ];
                let label = known
                    .iter()
                    .find(|(m, _)| *m == other)
                    .map_or_else(|| format!("{other:?}"), |(_, n)| (*n).to_string());
                return Err(Error::Unsupported(format!(
                    "zip entry {name:?} is compressed ({label}); hep-hist reads stored and deflated entries"
                )));
            }
        }
        let mut file = self.zip.by_index(index)?;
        let declared_size = file.size();
        let compressed_size = file.compressed_size();
        if method == CompressionMethod::Stored && declared_size > self.length {
            return Err(invalid(
                at,
                format!(
                    "the zip entry {name:?} claims {declared_size} bytes in an archive of {}",
                    self.length
                ),
            ));
        }
        if compressed_size > self.length {
            return Err(invalid(
                at,
                format!(
                    "the zip entry {name:?} claims {compressed_size} compressed bytes in an archive of {}",
                    self.length
                ),
            ));
        }
        let remaining = self.max_decompressed_bytes.saturating_sub(self.bytes_read);
        if declared_size > remaining {
            return Err(invalid(
                at,
                format!(
                    "the zip entry {name:?} claims {declared_size} bytes, exceeding the remaining decompressed-byte limit of {remaining} (max {})",
                    self.max_decompressed_bytes
                ),
            ));
        }
        if declared_size > isize::MAX as u64 {
            return Err(invalid(
                at,
                format!("the zip entry {name:?} claims {declared_size} bytes, which exceeds memory limits"),
            ));
        }
        // Cap pre-allocation so a lying header on a short/truncated stream cannot trigger OOM.
        let prealloc =
            usize::try_from(declared_size.min(MAX_PREALLOC)).unwrap_or(MAX_PREALLOC as usize);
        let mut bytes = Vec::with_capacity(prealloc);
        let map_io = |e: std::io::Error| match e.kind() {
            std::io::ErrorKind::InvalidData
            | std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::UnexpectedEof => {
                invalid(at, format!("the zip entry {name:?} is corrupt: {e}"))
            }
            _ => Error::Io(e),
        };
        // Read at most `declared_size` bytes without over-allocating at EOF, then probe one more byte on the stack:
        // hitting EOF triggers zip's Crc32Reader verification, while any extra byte rejects a lying header at once.
        let read_res = (&mut file).take(declared_size).read_to_end(&mut bytes);
        self.bytes_read = self.bytes_read.saturating_add(bytes.len() as u64);
        read_res.map_err(&map_io)?;
        if bytes.len() as u64 != declared_size {
            return Err(invalid(
                at,
                format!(
                    "the zip entry {name:?} holds {} of its {declared_size} bytes",
                    bytes.len()
                ),
            ));
        }
        let mut extra = [0u8; 1];
        let extra_read = loop {
            match file.read(&mut extra) {
                Ok(n) => break n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(map_io(e)),
            }
        };
        if extra_read > 0 {
            self.bytes_read = self.bytes_read.saturating_add(extra_read as u64);
            return Err(invalid(
                at,
                format!(
                    "the zip entry {name:?} yields more than its declared {declared_size} bytes"
                ),
            ));
        }
        Ok(bytes)
    }
}

struct Loader<'a, R> {
    reader: &'a mut ZipReader<R>,
    loaded: &'a mut HashSet<String>,
}

impl<R: Read + Seek> Arrays for Loader<'_, R> {
    fn load(&mut self, path: &str, at: &str) -> Result<Array> {
        if !self.loaded.insert(path.to_string()) {
            return Err(invalid(
                at,
                format!("the zip entry {path:?} is the array of an earlier key too"),
            ));
        }
        let bytes = self.reader.entry(path, at)?;
        npy::read(&bytes, &format!("{at} ({path})"))
    }
}

struct ZipSink<'a> {
    name: &'a str,
    entries: &'a mut Vec<(String, Vec<u8>)>,
}

impl ArraySink for ZipSink<'_> {
    fn storage_array(&mut self, out: &mut String, key: &str, shape: &[usize], array: ArrayRef<'_>) {
        let path = format!("{}_storage_{key}.npy", self.name);
        json::push_string(out, &path);
        self.entries.push((path, npy::write(shape, array)));
    }

    fn axis_array(
        &mut self,
        out: &mut String,
        axis_index: usize,
        key: &str,
        shape: &[usize],
        array: ArrayRef<'_>,
    ) {
        let path = format!("{}_axis_{axis_index}_{key}.npy", self.name);
        json::push_string(out, &path);
        self.entries.push((path, npy::write(shape, array)));
    }
}

/// Fast-path read of `(total_entries, relative_cd_offset)` from a trailing comment-free EOCD (or ZIP64 EOCD).
/// Returns `Ok(None)` when the archive has a comment, non-standard layout, or is too short, in which case the caller
/// falls back to scanning the central directory directly.
fn read_eocd_hint<R: Read + Seek>(reader: &mut R, length: u64) -> Result<Option<(u64, u64)>> {
    if length < 22 {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(length - 22))?;
    let mut eocd = [0u8; 22];
    reader.read_exact(&mut eocd)?;
    if &eocd[0..4] != b"PK\x05\x06" || u16::from_le_bytes([eocd[20], eocd[21]]) != 0 {
        return Ok(None);
    }
    let disk_entries = u16::from_le_bytes([eocd[8], eocd[9]]);
    let total_entries = u16::from_le_bytes([eocd[10], eocd[11]]);
    let cd_offset = u32::from_le_bytes([eocd[16], eocd[17], eocd[18], eocd[19]]);
    if disk_entries != u16::MAX && total_entries != u16::MAX && cd_offset != u32::MAX {
        return Ok((disk_entries == total_entries)
            .then_some((u64::from(total_entries), u64::from(cd_offset))));
    }
    // ZIP64 EOCD locator sits immediately before the 22-byte EOCD.
    if length < 22 + 20 {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(length - 42))?;
    let mut loc = [0u8; 20];
    reader.read_exact(&mut loc)?;
    if &loc[0..4] != b"PK\x06\x07" {
        return Ok(None);
    }
    let eocd64_off = u64::from_le_bytes([
        loc[8], loc[9], loc[10], loc[11], loc[12], loc[13], loc[14], loc[15],
    ]);
    if eocd64_off > length.saturating_sub(56) {
        return Ok(None);
    }
    reader.seek(SeekFrom::Start(eocd64_off))?;
    let mut eocd64 = [0u8; 56];
    reader.read_exact(&mut eocd64)?;
    if &eocd64[0..4] != b"PK\x06\x06" {
        return Ok(None);
    }
    let disk_entries = u64::from_le_bytes([
        eocd64[24], eocd64[25], eocd64[26], eocd64[27], eocd64[28], eocd64[29], eocd64[30],
        eocd64[31],
    ]);
    let total_entries = u64::from_le_bytes([
        eocd64[32], eocd64[33], eocd64[34], eocd64[35], eocd64[36], eocd64[37], eocd64[38],
        eocd64[39],
    ]);
    let cd_offset = u64::from_le_bytes([
        eocd64[48], eocd64[49], eocd64[50], eocd64[51], eocd64[52], eocd64[53], eocd64[54],
        eocd64[55],
    ]);
    Ok((disk_entries == total_entries).then_some((total_entries, cd_offset)))
}

/// Scans the central directory from `cd_start` and rejects duplicate `.json` entry names.
fn check_central_directory_duplicate_json<R: Read + Seek>(
    reader: &mut R,
    cd_start: u64,
    length: u64,
) -> Result<()> {
    reader.seek(SeekFrom::Start(cd_start))?;
    let mut seen_json = HashSet::new();
    let mut pos = cd_start;
    while pos.saturating_add(46) <= length {
        let mut hdr = [0u8; 46];
        reader.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"PK\x01\x02" {
            break;
        }
        let flags = u16::from_le_bytes([hdr[8], hdr[9]]);
        let name_len = u16::from_le_bytes([hdr[28], hdr[29]]) as usize;
        let extra_len = u16::from_le_bytes([hdr[30], hdr[31]]) as usize;
        let comment_len = u16::from_le_bytes([hdr[32], hdr[33]]) as usize;
        let record_tail = (name_len as u64)
            .saturating_add(extra_len as u64)
            .saturating_add(comment_len as u64);
        let next_pos = pos.saturating_add(46).saturating_add(record_tail);
        if next_pos > length {
            break;
        }
        let mut name_raw = vec![0u8; name_len];
        reader.read_exact(&mut name_raw)?;
        let mut extra = vec![0u8; extra_len];
        if extra_len > 0 {
            reader.read_exact(&mut extra)?;
        }
        if comment_len > 0 {
            reader.seek(SeekFrom::Current(comment_len as i64))?;
        }
        let entry_name = decode_zip_name(&name_raw, flags & (1 << 11) != 0, &extra);
        if entry_name.ends_with(".json") && !seen_json.insert(entry_name.clone()) {
            return Err(invalid(
                &entry_name,
                format!("the zip entry {entry_name:?} appears more than once"),
            ));
        }
        pos = next_pos;
    }
    Ok(())
}

/// Decodes a ZIP central-directory entry name matching the `zip` crate (Info-ZIP Unicode Path extra field `0x7075`,
/// UTF-8 flag bit 11, or CP437).
fn decode_zip_name(raw: &[u8], is_utf8: bool, extra: &[u8]) -> String {
    if let Some(unicode) = unicode_path_extra(raw, extra) {
        return unicode;
    }
    if is_utf8 || raw.is_ascii() {
        return String::from_utf8_lossy(raw).into_owned();
    }
    raw.iter()
        .map(|&b| {
            if b < 0x80 {
                b as char
            } else {
                CP437[(b - 0x80) as usize]
            }
        })
        .collect()
}

/// Extracts a valid Info-ZIP Unicode Path extra field (`0x7075`) if present and its CRC32 matches `raw`.
fn unicode_path_extra(raw: &[u8], extra: &[u8]) -> Option<String> {
    let mut i = 0;
    while i + 4 <= extra.len() {
        let id = u16::from_le_bytes([extra[i], extra[i + 1]]);
        let len = u16::from_le_bytes([extra[i + 2], extra[i + 3]]) as usize;
        let start = i + 4;
        let end = start.checked_add(len)?;
        if end > extra.len() {
            return None;
        }
        if id == 0x7075 && len >= 5 && extra[start] == 1 {
            let expected_crc = u32::from_le_bytes([
                extra[start + 1],
                extra[start + 2],
                extra[start + 3],
                extra[start + 4],
            ]);
            if crc32_ieee(raw) == expected_crc {
                return String::from_utf8(extra[start + 5..end].to_vec()).ok();
            }
        }
        i = end;
    }
    None
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// IBM PC Code Page 437 upper half (0x80..=0xFF).
#[rustfmt::skip]
const CP437: [char; 128] = [
    '\u{00c7}', '\u{00fc}', '\u{00e9}', '\u{00e2}', '\u{00e4}', '\u{00e0}', '\u{00e5}', '\u{00e7}',
    '\u{00ea}', '\u{00eb}', '\u{00e8}', '\u{00ef}', '\u{00ee}', '\u{00ec}', '\u{00c4}', '\u{00c5}',
    '\u{00c9}', '\u{00e6}', '\u{00c6}', '\u{00f4}', '\u{00f6}', '\u{00f2}', '\u{00fb}', '\u{00f9}',
    '\u{00ff}', '\u{00d6}', '\u{00dc}', '\u{00a2}', '\u{00a3}', '\u{00a5}', '\u{20a7}', '\u{0192}',
    '\u{00e1}', '\u{00ed}', '\u{00f3}', '\u{00fa}', '\u{00f1}', '\u{00d1}', '\u{00aa}', '\u{00ba}',
    '\u{00bf}', '\u{2310}', '\u{00ac}', '\u{00bd}', '\u{00bc}', '\u{00a1}', '\u{00ab}', '\u{00bb}',
    '\u{2591}', '\u{2592}', '\u{2593}', '\u{2502}', '\u{2524}', '\u{2561}', '\u{2562}', '\u{2556}',
    '\u{2555}', '\u{2563}', '\u{2551}', '\u{2557}', '\u{255d}', '\u{255c}', '\u{255b}', '\u{2510}',
    '\u{2514}', '\u{2534}', '\u{252c}', '\u{251c}', '\u{2500}', '\u{253c}', '\u{255e}', '\u{255f}',
    '\u{255a}', '\u{2554}', '\u{2569}', '\u{2566}', '\u{2560}', '\u{2550}', '\u{256c}', '\u{2567}',
    '\u{2568}', '\u{2564}', '\u{2565}', '\u{2559}', '\u{2558}', '\u{2552}', '\u{2553}', '\u{256b}',
    '\u{256a}', '\u{2518}', '\u{250c}', '\u{2588}', '\u{2584}', '\u{258c}', '\u{2590}', '\u{2580}',
    '\u{03b1}', '\u{00df}', '\u{0393}', '\u{03c0}', '\u{03a3}', '\u{03c3}', '\u{00b5}', '\u{03c4}',
    '\u{03a6}', '\u{0398}', '\u{03a9}', '\u{03b4}', '\u{221e}', '\u{03c6}', '\u{03b5}', '\u{2229}',
    '\u{2261}', '\u{00b1}', '\u{2265}', '\u{2264}', '\u{2320}', '\u{2321}', '\u{00f7}', '\u{2248}',
    '\u{00b0}', '\u{2219}', '\u{00b7}', '\u{221a}', '\u{207f}', '\u{00b2}', '\u{25a0}', '\u{00a0}',
];

#[cfg(test)]
mod tests {
    use std::io::Cursor;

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
        let hint = read_eocd_hint(&mut cursor, len).unwrap();
        let zip = ZipArchive::new(Cursor::new(&bytes)).unwrap();
        assert_eq!(
            hint,
            Some((zip.len() as u64, zip.central_directory_start()))
        );
    }

    #[test]
    fn crc32_ieee_matches_standard_check_value() {
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn decode_zip_name_handles_utf8_cp437_and_unicode_extra() {
        assert_eq!(decode_zip_name(b"h.json", false, &[]), "h.json");
        assert_eq!(
            decode_zip_name("caf\u{00e9}.json".as_bytes(), true, &[]),
            "caf\u{00e9}.json"
        );
        // CP437 0x82 = 'é'
        assert_eq!(
            decode_zip_name(&[b'a', 0x82, b'.', b'j', b's', b'o', b'n'], false, &[]),
            "a\u{00e9}.json"
        );
        // Info-ZIP Unicode Path Extra Field (0x7075)
        let raw = b"fallback.json";
        let unicode = "unicod\u{00e9}.json";
        let mut extra = Vec::new();
        extra.extend_from_slice(&0x7075u16.to_le_bytes());
        extra.extend_from_slice(&((5 + unicode.len()) as u16).to_le_bytes());
        extra.push(1);
        extra.extend_from_slice(&crc32_ieee(raw).to_le_bytes());
        extra.extend_from_slice(unicode.as_bytes());
        assert_eq!(decode_zip_name(raw, false, &extra), unicode);
    }
}
