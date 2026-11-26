//! The zip form: per histogram `name`, an entry `name.json` holding the histogram as JSON with each array replaced
//! by the path of an entry of `.npy` data, as `uhi.io.zip.write` lays it out: `name_storage_values.npy` (one per
//! storage array), `name_axis_0_edges.npy` (the edges of a variable axis). Categories stay inline, as uhi keeps
//! them. A name may hold `/` (`run1/h` is the entry `run1/h.json`).
//!
//! Entries are written uncompressed (stored), as Python's `zipfile.ZipFile(path, "w")` writes them by default and
//! the `uhi` command does, and dated 1980-01-01 so that the same histograms give the same bytes. Only stored
//! entries are read: an entry compressed with Deflate or another method is refused with `Error::Unsupported`
//! naming it.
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
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use ::zip::write::SimpleFileOptions;
use ::zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::array::Array;
use crate::error::{invalid, Error, Result};
use crate::histogram::Histogram;
use crate::json::{self, Arrays, Budget, Sink};
use crate::npy;

/// Writes the histograms into a new zip archive and returns the writer. Names must be unique, not empty and not
/// `uhi_schema`.
pub fn write<'a, W: Write + Seek, N: AsRef<str>>(writer: W, histograms: impl IntoIterator<Item = (N, &'a Histogram)>) -> Result<W> {
    let mut zip = ZipWriter::new(writer);
    let mut names = HashSet::new();
    for (name, h) in histograms {
        let name = name.as_ref();
        json::check_name(name, &mut names)?;
        h.validate().map_err(|e| json::prefixed(e, &format!("{name}.json:")))?;
        let mut entries = Vec::new();
        let mut text = String::new();
        json::write_histogram(&mut text, h, &mut Sink::Zip { name, entries: &mut entries });
        entries.push((format!("{name}.json"), text.into_bytes()));
        for (path, bytes) in entries {
            let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored).large_file(bytes.len() >= u32::MAX as usize);
            zip.start_file(path, options)?;
            zip.write_all(&bytes)?;
        }
    }
    Ok(zip.finish()?)
}

/// Writes the histograms into a new zip file at `path` (replacing a file there).
pub fn write_file<'a, N: AsRef<str>>(path: impl AsRef<Path>, histograms: impl IntoIterator<Item = (N, &'a Histogram)>) -> Result<()> {
    let file = std::fs::File::create(path)?;
    write(std::io::BufWriter::new(file), histograms)?.flush()?;
    Ok(())
}

/// Reads every histogram of a zip archive: each entry whose name ends in `.json`, by the name before `.json`, as
/// `uhi validate` and `uhi add` find them. An array may be inline in the JSON or the path of a `.npy` entry; each
/// `.npy` entry is read once at most (a second reference to the same one is refused), so that the entries read
/// add up to no more than the archive.
/// Sparse storages can make it allocate up to 2 GiB whatever the size of the file; the crate documentation
/// ("What reading allocates") says what a file can make it allocate.
pub fn read<R: Read + Seek>(reader: R) -> Result<BTreeMap<String, Histogram>> {
    let mut archive = Archive::new(reader)?;
    let names: Vec<String> = archive.zip.file_names().filter(|n| n.ends_with(".json")).map(String::from).collect();
    let mut budget = Budget::new();
    let mut out = BTreeMap::new();
    for entry in names {
        let text = archive.entry(&entry, &entry)?;
        let text = String::from_utf8(text).map_err(|_| invalid(&entry, "the JSON entry is not UTF-8 text"))?;
        let mut value = json::parse(&text).map_err(|e| match e {
            Error::Json(e) => invalid(&entry, format!("JSON syntax: {e}")),
            other => other,
        })?;
        let h = json::histogram(&mut value, &format!("{entry}:"), &mut archive, &mut budget)?;
        out.insert(entry[..entry.len() - 5].to_string(), h);
    }
    Ok(out)
}

/// Reads every histogram of the zip file at `path`. As `read`, sparse storages can make it allocate up to 2 GiB.
pub fn read_file(path: impl AsRef<Path>) -> Result<BTreeMap<String, Histogram>> {
    read(std::io::BufReader::new(std::fs::File::open(path)?))
}

struct Archive<R: Read + Seek> {
    zip: ZipArchive<R>,
    length: u64,
    loaded: HashSet<String>,
}

impl<R: Read + Seek> Archive<R> {
    fn new(mut reader: R) -> Result<Self> {
        let length = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        Ok(Archive { zip: ZipArchive::new(reader)?, length, loaded: HashSet::new() })
    }

    /// The bytes of a stored entry, at most the archive's length.
    fn entry(&mut self, name: &str, at: &str) -> Result<Vec<u8>> {
        let Some(index) = self.zip.index_for_name(name) else { return Err(invalid(at, format!("the zip file has no entry {name:?}"))) };
        // Raw, the entry can be looked at whatever its compression; then read decoded, with its CRC checked.
        let method = self.zip.by_index_raw(index)?.compression();
        if method != CompressionMethod::Stored {
            // Without the zip crate's compression features, the methods have no names of their own.
            use CompressionMethod as M;
            let known = [
                (M::DEFLATE, "Deflate, method 8"),
                (M::DEFLATE64, "Deflate64, method 9"),
                (M::BZIP2, "bzip2, method 12"),
                (M::LZMA, "LZMA, method 14"),
                (M::ZSTD, "Zstandard, method 93"),
                (M::XZ, "XZ, method 95"),
                (M::AES, "AES encryption, method 99"),
            ];
            let method = known.iter().find(|(m, _)| *m == method).map_or_else(|| format!("{method:?}"), |(_, n)| n.to_string());
            return Err(Error::Unsupported(format!("zip entry {name:?} is compressed ({method}); hep-hist reads stored entries, as uhi writes them")));
        }
        let mut file = self.zip.by_index(index)?;
        let size = file.size();
        if size > self.length {
            return Err(invalid(at, format!("the zip entry {name:?} claims {size} bytes in an archive of {}", self.length)));
        }
        // Stored, the entry is `size` bytes, and `size` is at most the archive's length.
        let mut bytes = Vec::with_capacity(size as usize);
        (&mut file).take(size).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != size {
            return Err(invalid(at, format!("the zip entry {name:?} holds {} of its {size} bytes", bytes.len())));
        }
        Ok(bytes)
    }
}

impl<R: Read + Seek> Arrays for Archive<R> {
    fn load(&mut self, path: &str, at: &str) -> Result<Array> {
        if !self.loaded.insert(path.to_string()) {
            return Err(invalid(at, format!("the zip entry {path:?} is the array of an earlier key too")));
        }
        let bytes = self.entry(path, at)?;
        npy::read(&bytes, &format!("{at} ({path})"))
    }
}
