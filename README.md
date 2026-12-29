# hep-hist

[![GitHub CI + UHI/ROOT Oracle](https://github.com/derekgrove/hep-hist/actions/workflows/ci.yml/badge.svg)](https://github.com/derekgrove/hep-hist/actions/workflows/ci.yml)
[![CERN GitLab CI](https://gitlab.cern.ch/dgrove/hep-hist/badges/main/pipeline.svg)](https://gitlab.cern.ch/dgrove/hep-hist/-/pipelines)
[![crates.io](https://img.shields.io/crates/v/hep-hist.svg)](https://crates.io/crates/hep-hist)
[![docs.rs](https://docs.rs/hep-hist/badge.svg)](https://docs.rs/hep-hist)

UHI histograms in pure Rust (`#![forbid(unsafe_code)]`, zero C dependencies): `hep-hist` reads and writes the
Scikit-HEP Unified Histogram Interface serialization, the format `hist` and `boost-histogram` save histograms in, so
that a Rust program hands histograms to Python and takes them back cleanly. It implements `uhi_schema` 1 as uhi 1.2.1
specifies it (`docs/serialization.md`, `histogram.schema.json`, `histograms.schema.json`, `uhi.io.to_sparse`,
`uhi.io.ops.add`, and `uhi.io.root` / `uhi.io.uproot`), in its JSON form, its zip form (stored and pure-Rust Deflate),
and—with the `root` feature—as Format 1.0 `ROOT::RNTuple` objects alongside conversions from and to
[`hep-root`](https://crates.io/crates/hep-root) 0.8's ROOT histograms and profiles.

A histogram holds its axes (`regular`, `variable`, `category_str`, `category_int`, `boolean`, each with its
underflow, overflow, circular or flow flags, builders, accessors, coordinate/category bin lookup, and its own
`metadata` and `writer_info`), one storage (`int`, `double`, `weighted`, `mean` or `weighted_mean`, or metadata-only
empty) and the histogram's `metadata` and `writer_info`. Every array of the storage holds all cells, flow bins
included, in row-major order (the last axis fastest), as hist's `values(flow=True)` returns them. Histograms with
matching axes and storage types can be merged bin-by-bin (`Histogram::add`, `Histogram::merge`, implementing
`uhi.io.ops.add`); filling individual events is left to callers.

Numbers keep their bits between Rust and Python: each number of a JSON text is read as Python's `float()` reads it,
and each one written is read back by Python as the same `f64`. What boost-histogram and hist keep in `writer_info`
(transforms, growth, the `AtomicInt64` and `Unlimited` storages, the Integer axis) is kept and written back, so they
rebuild the same histogram; `Axis::integer` makes boost-histogram's Integer axis (`hist.axis.Integer`), whose bounds
are written as JSON integers, as boost-histogram needs them (including empty growing `Integer(0, 0)` axes).

```rust
use hep_hist::{json, Axis, Histogram, Storage};

fn main() -> Result<(), hep_hist::Error> {
    // Two bins from 0 to 100 GeV, with underflow and overflow: four cells.
    let pt = Axis::regular(2, 0.0, 100.0)
        .with_metadata("name", "pt")
        .with_metadata("label", "p_T [GeV]");
    let h1 = Histogram::new(
        vec![pt.clone()],
        Storage::Weighted { values: vec![0.0, 12.5, 3.0, 1.0], variances: vec![0.0, 9.5, 2.0, 1.0] },
    )?
    .with_metadata("name", "jets")
    .with_metadata("year", 2026);
    let h2 = Histogram::new(
        vec![pt],
        Storage::Weighted { values: vec![0.0, 2.5, 1.0, 0.0], variances: vec![0.0, 1.5, 0.5, 0.0] },
    )?;
    let sum = h1.add(&h2)?;
    assert_eq!((sum.shape(true), sum.values(false)), (vec![4], vec![15.0, 4.0]));
    let text = json::to_string_sparse(&sum)?;
    assert!(json::from_str(&text)?.eq_bits(&sum));
    Ok(())
}
```

Written to `jets.json`, it is one line of Python away: `hist.Hist(json.load(open("jets.json")))`.

## JSON and zip

`json::to_string` and `json::from_str` write and read a file holding one histogram (the form with `uhi_schema` at the
top), `json::to_string_named` and `json::from_str_named` a file holding a dictionary of named histograms, and
`json::read_str` / `json::JsonFile` auto-detects either form in a single pass. Streaming and file helpers
(`from_reader*`, `read_file*`, `to_writer*`, `write_file*`), pretty-printing (`to_string_pretty`,
`to_string_named_pretty`), and UHI 1.2.1 sparse serialization (`to_string_sparse`, `to_string_named_sparse`,
`json::WriteOptions`) are all provided. Python's `json` module, which uhi uses, writes non-finite numbers as `NaN`,
`Infinity` and `-Infinity` (boost-histogram puts NaN in the variances of the empty cells of a `weighted_mean`
storage): hep-hist reads and writes them the same way, so its files are those Python reads, and strict JSON parsers
refuse them as they refuse Python's.

`zip::write` and `zip::read` (and `write_file`, `read_file`) write and read the zip form for any number of named
histograms: for a histogram `name`, the entry `name.json` holds the histogram as JSON with each array replaced by the
path of a `.npy` entry, laid out as `uhi.io.zip.write` lays them out (`name_storage_values.npy`,
`name_storage_index.npy` when sparse, `name_axis_0_edges.npy`, ...). The `.npy` files are read and written by hep-hist
itself: versions 1.0, 2.0 and 3.0, integers of 1 to 8 bytes, 32- and 64-bit floats, either byte order, C or Fortran
order (boost-histogram writes Fortran-ordered arrays) are read; `<i8` and `<f8` in C order are written, byte for byte
as `numpy.save` writes them. Entries are stored uncompressed by default and dated 1980-01-01 so the same histograms
give the same bytes; `zip::write_with` and `zip::write_file_with` accept `zip::WriteOptions` to enable pure-Rust
Deflate compression (`Compression::Deflated`, via `zlib-rs`) or sparse storage encoding. Both stored and Deflated
entries are read with full CRC32 verification and streaming decompression bounds (`DEFAULT_MAX_DECOMPRESSED_BYTES`,
2 GiB, configurable on `zip::ZipReader`); other compression methods are refused by name. Use `zip::ZipReader`,
`zip::names`, `zip::read_one` or `zip::read_file_one` to list and selectively decode histograms without reading the
rest of the archive. In Python: `hist.Hist(uhi.io.zip.read(zipfile.ZipFile("out.zip"), "jets"))`.

```rust
use std::io::Cursor;
use hep_hist::zip::{self, Compression, WriteOptions, ZipReader};
use hep_hist::{Axis, Histogram, StorageType};

fn main() -> Result<(), hep_hist::Error> {
    let channels = Histogram::zeros(
        vec![Axis::category_str(["ee", "mumu", "emu"]), Axis::boolean()],
        StorageType::Int,
    )?;
    let opts = WriteOptions::new().with_compression(Compression::Deflated).with_sparse(true);
    let bytes = zip::write_with(Cursor::new(Vec::new()), [("signal/channels", &channels)], &opts)?.into_inner();
    let mut reader = ZipReader::new(Cursor::new(bytes))?;
    assert_eq!(reader.names(), ["signal/channels"]);
    assert_eq!(reader.read("signal/channels")?.shape(true), [4, 2]);
    Ok(())
}
```

Reading checks what the schema requires (no unknown key, no missing one, known axis and storage types, unique
categories, integers where it asks for them, `uhi_schema` 1) and what boost-histogram needs to build the axes, which
the schema leaves open: edges finite and increasing, a regular axis finite and of non-zero width (with 0-bin regular
axes allowed only for valid `Integer` axes), and arrays whose shapes match the axes (including multidimensional
zero-extent inline arrays). Each failure is an error that names where it is (`axes[1].edges`,
`["h1"].storage.values`, `run1/h.json:storage.variances (run1/h_storage_variances.npy)`) and why. Sparse storages are
read and filled in as dense ones (as `uhi.io.from_sparse` does), empty (metadata-only) storages stay empty, and the
single value of a histogram without axes may be a number or a list of one. Each `.npy` entry of an archive is read
once at most. Malformed input is an error, never a panic.

### What reading allocates

A file can make the reader allocate the following, and nothing else of a size the file chooses:

- Dense storages, edges and categories: the numbers and strings the file holds, 8 bytes a number. A number takes at
  least 2 bytes of JSON text (a digit and a separator), so these arrays take at most 4 bytes per byte of text; in a
  `.npy` entry a number takes at least 1 byte, so at most 8 bytes per byte of the entry, and 16 while a
  Fortran-ordered array is copied into C order.
- Sparse storages: the dense arrays filled in from them, cells x arrays of the storage (1 to 4) x 8 bytes, whatever
  the size of the file. Sparse `int` values are validated on the compact sparse slice before the dense `i64` array is
  allocated. The sparse storages of one file together fill in at most `MAX_CELLS` numbers, 2 GiB: a file of a few
  hundred bytes can make the reader allocate that much. Each filled cell the file lists also takes its index and a
  position (about 24 bytes).
- Empty storages: nothing; the storage keeps its type only (`Histogram::values` makes zeros when asked).
- While a JSON text is parsed, before anything in it is checked, a tree of it: each rectangular nested list of numbers
  is one array of 8 bytes a number, and any other value (an object, a string, a list that is not rectangular and each
  element of it) a node of at most 32 bytes and its contents. For the files uhi and hep-hist write this is the 4 bytes
  per byte of text above (up to twice that while a list grows); the worst text found, lists of empty lists and numbers
  mixed, which no valid file holds, takes 36 bytes per byte of text. The tree is freed when the histogram is built.
- The text and compressed streams themselves: `json::from_str` reads the caller's text without copying it (`NaN`,
  `Infinity` and `-Infinity` are replaced while it is read); `zip::read` and `zip::ZipReader` read one entry at a time
  with CRC32 verification, capping per-entry pre-allocation at 64 KiB, refusing stored entries longer than the archive,
  and enforcing a streaming cumulative decompressed-bytes budget (default `DEFAULT_MAX_DECOMPRESSED_BYTES`, 2 GiB,
  configurable via `ZipReader::with_max_decompressed_bytes`) to block zip bombs. The zip crate keeps an index of the
  archive's entries.
- UHI-in-RNTuple readers (`root` feature) read each vector field at most once and enforce the same `MAX_AXES`,
  `MAX_CELLS`, and sparse fill-in limits.

A histogram has at most `MAX_AXES` (64) axes and `MAX_CELLS` (2^28) cells, flow bins included, and no single axis may
exceed `MAX_CELLS` cells (flow included). A dense storage of `MAX_CELLS` cells is read only from a file that holds all
its numbers. Measured: a 16 MB JSON file of one `weighted_mean` histogram of 1,000,000 cells is read with a peak of
52 MB, whether its variances are numbers or `NaN`; a 74 MB one whose numbers have 16 or 17 significant digits, with a
peak of 110 MB.

Not implemented: the HDF5 form of the specification, which is out of scope.

## ROOT histograms, profiles, and RNTuples (feature `root`)

`Histogram::try_from` converts hep-root's `Histogram1D`, `Histogram2D`, `Histogram3D`, `AnyHistogram`, `Profile`,
`Profile2D`, `Profile3D`, `NdHistogram` (`THn*`), and `SparseHistogram` (`THnSparse*`), laid out as uproot 5.7's
`to_hist()` lays out the same object: regular or variable axes with underflow and overflow (an axis with a label on
every bin becomes `category_str`, without ROOT's underflow cell along it); `weighted` storage when the histogram keeps
`fSumw2`, otherwise `int` for the integer kinds and `double` for `F` and `D`; `mean` or (with `fBinSumw2`)
`weighted_mean` storage for a profile; the name and title in `metadata`.

`root::to_root` makes an object for hep-root's writer, and `root::add` adds it to a `write::Directory`, as uproot 5.7
writes the same `hist` object, so that PyROOT reads the same from either file: `TH1L`, `TH2L`, `TH3L` for an `int`
storage, `TH1D` ... `TH3D` for `double` and (with `fSumw2`) `weighted`, `TProfile`, `TProfile2D`, and `TProfile3D` for
`mean` and `weighted_mean`; category axes as labelled bins, a boolean axis as two bins. Where uproot writes nothing
(int storages, 2D/3D profiles, a profile axis without a flow bin), the object is the one that reads back through
`Histogram::try_from` as the same histogram. The `root` module says exactly what each conversion keeps, drops and
refuses, and where its file and uproot's differ.

For lossless UHI 1.2.1 serialization inside ROOT files (arbitrary dimensions, circular/flow flags, category/boolean
axes, metadata, and `writer_info`, matching Python's `uhi.io.root` and `uhi.io.uproot`), `root::write_rntuple` /
`root::write_rntuples` (with `root::RntupleOptions`, supporting dense, sparse, and compressed Format 1.0
`ROOT::RNTuple`s) and `root::read_rntuple` / `root::read_rntuples` read and write UHI histograms directly.

```rust,no_run
use hep_hist::root::{self, RntupleOptions};
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = RootFile::open(LocalFile::open("shapes.root")?)?;
    let h = hep_hist::Histogram::try_from(&file.histogram2d_at("bin1/mass_vs_pt")?)?;
    hep_hist::zip::write_file("shapes.zip", [("bin1/mass_vs_pt", &h)])?;
    // Back to a classic TH2D written by hep-root:
    let mut out = hep_root::write::Directory::new();
    root::add(&mut out, "mass_vs_pt", &h)?;
    out.write_file("copy.root", &hep_root::write::Options::default())?;
    // Or lossless UHI 1.2.1 inside a Format 1.0 ROOT::RNTuple:
    root::write_rntuple_file("uhi.root", "mass_vs_pt", &h, &RntupleOptions::new().with_sparse(true))?;
    Ok(())
}
```

## Verification

All unit tests, integration tests, hostile-input mutation tests, Python/ROOT fixtures, and cross-tool oracle scripts are checked into this repository and included in the crates.io package:

```sh
cargo test --all-targets --locked
cargo test --all-targets --all-features --locked
cargo test --doc --all-features --locked
```

| Suite | Coverage |
| :--- | :--- |
| `tests/histogram.rs` | Axes, builders/accessors/bin lookups, validation bounds, `select`, `Histogram::add`/`merge` (`uhi.io.ops.add`), `eq_bits`, `MetadataValue` |
| `tests/json.rs` | Single/named/`JsonFile`, pretty & sparse writing (`to_sparse`), bit-exact `f64`, zero-extent arrays, `> 2^53` mixed int/float, schema errors |
| `tests/zip.rs` | Stored & pure-Rust Deflate (`zlib-rs`), sparse ZIP, CRC32 verification, central-directory validation, selective `ZipReader`, 4 zip-bomb defenses |
| `tests/python.rs` | 95-histogram `boost-histogram` catalogue, 37 filled `hist.Hist` bit-exact JSON/ZIP parity, `deflated.zip`, `dtypes.zip`, `numpy.save` parity |
| `tests/root.rs` (`root`) | `TH1`–`TH3`, `TProfile`–`TProfile3D`, `THn*`/`THnSparse*`, non-dyadic profile stability, Format 1.0 UHI-in-RNTuple round-trips |
| `tests/malformed.rs` | Truncation & byte-mutation fuzzing of JSON, stored/deflated ZIP, `.npy` headers/shapes, zip bombs, and UHI-in-RNTuple files; hostile nesting, overflowing shapes, sparse indices, array lengths, edges and categories |
| `src/*.rs` & `README.md` | Unit tests (`.npy` versions, `serde_json/arbitrary_precision` compatibility, ZIP EOCD/CP437) and doctests |

With local Python (`uhi[schema] >= 1.2.1`, `boost-histogram`, `hist`, `uproot`) and/or CERN ROOT 6.38, `./tests/vectors/verify_all.sh` runs the Rust suite plus every live cross-tool oracle (`uhi_vectors.py`, `verify_interop.py`, `compare_with_uproot.py`, `compare_root_writers.py`, `compare_titles.py`). The same suite runs publicly on every push in [GitHub Actions](https://github.com/derekgrove/hep-hist/actions/workflows/ci.yml) inside an official CERN ROOT 6.38 container alongside Rust 1.87 MSRV checks. See [docs/verification.md](docs/verification.md) and [tests/vectors/README.md](tests/vectors/README.md) for details.

Minimum Rust version: 1.87 (`hep-root` 0.8; `zip` is kept below 7.4, which needs 1.88).

Source: <https://gitlab.cern.ch/dgrove/hep-hist> (mirror: <https://github.com/derekgrove/hep-hist>). Licensed under the MIT license.
