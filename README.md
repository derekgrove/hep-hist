# hep-hist

UHI histograms in pure Rust: hep-hist reads and writes the Scikit-HEP Unified Histogram Interface serialization,
the format `hist` and `boost-histogram` save histograms in, so that a Rust program hands histograms to Python and
takes them back without ROOT files. It implements `uhi_schema` 1 as uhi 1.2.1 specifies it (`docs/serialization.md`,
`histogram.schema.json` and `histograms.schema.json` of that release, the same on uhi's main branch on 2026-11-02),
in its JSON form and its zip form. With the `root` feature it converts the histograms and profiles
[`hep-root`](https://crates.io/crates/hep-root) reads into UHI histograms, and UHI histograms of one to three axes
back into hep-root's writer.

A histogram holds its axes (`regular`, `variable`, `category_str`, `category_int`, `boolean`, each with its
underflow, overflow, circular or flow flags and its own `metadata` and `writer_info`), one storage (`int`,
`double`, `weighted`, `mean` or `weighted_mean`) and the histogram's `metadata` and `writer_info`. Every array of
the storage holds all cells, flow bins included, in row-major order (the last axis fastest), as hist's
`values(flow=True)` returns them. No filling or arithmetic is offered.

Numbers keep their bits between Rust and Python: each number of a JSON text is read as Python's `float()` reads it,
and each one written is read back by Python as the same `f64`. What boost-histogram and hist keep in `writer_info`
(transforms, growth, the `AtomicInt64` and `Unlimited` storages, the Integer axis) is kept and written back, so they
rebuild the same histogram; `Axis::integer` makes boost-histogram's Integer axis (`hist.axis.Integer`), whose
bounds are written as JSON integers, as boost-histogram needs them.

```rust
use hep_hist::{json, Axis, Histogram, Storage};

fn main() -> Result<(), hep_hist::Error> {
    // Two bins from 0 to 100 GeV, with underflow and overflow: four cells.
    let pt = Axis::regular(2, 0.0, 100.0).with_metadata("name", "pt").with_metadata("label", "p_T [GeV]");
    let h = Histogram::new(vec![pt], Storage::Weighted { values: vec![0.0, 12.5, 3.0, 1.0], variances: vec![0.0, 9.5, 2.0, 1.0] })?
        .with_metadata("name", "jets");
    assert_eq!((h.shape(true), h.values(false)), (vec![4], vec![12.5, 3.0]));
    let text = json::to_string(&h)?;
    assert_eq!(json::from_str(&text)?, h);
    Ok(())
}
```

Written to `jets.json`, it is one line of Python away: `hist.Hist(json.load(open("jets.json")))`.

## JSON and zip

`json::to_string` and `json::from_str` write and read a file holding one histogram (the form with `uhi_schema` at
the top), `json::to_string_named` and `json::from_str_named` a file holding a dictionary of named histograms. The
arrays are nested lists. Python's `json` module, which uhi uses, writes non-finite numbers as `NaN`, `Infinity` and
`-Infinity` (boost-histogram puts NaN in the variances of the empty cells of a `weighted_mean` storage): hep-hist
reads and writes them the same way, so its files are those Python reads, and strict JSON parsers refuse them as
they refuse Python's.

`zip::write` and `zip::read` (and `write_file`, `read_file`) write and read the zip form for any number of named
histograms: for a histogram `name`, the entry `name.json` holds the histogram as JSON with each array replaced by
the path of a `.npy` entry, laid out as `uhi.io.zip.write` lays them out (`name_storage_values.npy`,
`name_axis_0_edges.npy`, ...). The `.npy` files are read and written by hep-hist itself: integers of 1 to 8 bytes,
32- and 64-bit floats, either byte order, C or Fortran order (boost-histogram writes Fortran-ordered arrays) are
read; `<i8` and `<f8` in C order are written, byte for byte as `numpy.save` writes them. Entries are stored
uncompressed, as uhi writes them, and dated 1980-01-01, so the same histograms give the same bytes; a compressed
entry is refused by name. In Python: `hist.Hist(uhi.io.zip.read(zipfile.ZipFile("out.zip"), "jets"))`.

```rust
use std::io::Cursor;
use hep_hist::{zip, Axis, Histogram, StorageType};

fn main() -> Result<(), hep_hist::Error> {
    let channels = Histogram::zeros(vec![Axis::category_str(["ee", "mumu", "emu"]), Axis::boolean()], StorageType::Int)?;
    let bytes = zip::write(Cursor::new(Vec::new()), [("signal/channels", &channels)])?.into_inner();
    let read = zip::read(Cursor::new(bytes))?;
    assert_eq!(read["signal/channels"].shape(true), [4, 2]);
    Ok(())
}
```

Reading checks what the schema requires (no unknown key, no missing one, known axis and storage types, unique
categories, integers where it asks for them, `uhi_schema` 1) and what boost-histogram needs to build the axes, which
the schema leaves open: edges finite and increasing, a regular axis finite and of non-zero width, and arrays whose
shapes match the axes. Each failure is an error that names where it is
(`axes[1].edges`, `["h1"].storage.values`, `run1/h.json:storage.variances (run1/h_storage_variances.npy)`) and
why. Sparse storages are read and filled in as dense ones (as `uhi.io.from_sparse` does), empty
(metadata-only) storages stay empty, and the single value of a histogram without axes may be a number or a list of
one. Each `.npy` entry of an archive is read once at most. Malformed input is an error, never a panic.

### What reading allocates

A file can make the reader allocate the following, and nothing else of a size the file chooses:

- Dense storages, edges and categories: the numbers and strings the file holds, 8 bytes a number. A number takes
  at least 2 bytes of JSON text (a digit and a separator), so these arrays take at most 4 bytes per byte of text;
  in a `.npy` entry a number takes at least 1 byte, so at most 8 bytes per byte of the entry, and 16 while a
  Fortran-ordered array is copied into C order.
- Sparse storages: the dense arrays filled in from them, cells x arrays of the storage (1 to 4) x 8 bytes, whatever
  the size of the file. The sparse storages of one file together fill in at most `MAX_CELLS` numbers, 2 GiB: a
  file of a few hundred bytes can make the reader allocate that much. Each filled cell the file lists also takes
  its index and a position (about 24 bytes).
- Empty storages: nothing; the storage keeps its type only (`Histogram::values` makes zeros when asked).
- While a JSON text is parsed, before anything in it is checked, a tree of it: each rectangular nested list of
  numbers is one array of 8 bytes a number, and any other value (an object, a string, a list that is not
  rectangular and each element of it) a node of 32 bytes and its contents. For the files uhi and hep-hist write
  this is the 4 bytes per byte of text above (up to twice that while a list grows); the worst text found, lists
  of empty lists and numbers mixed, which no valid file holds, takes 36 bytes per byte of text. The tree is freed
  when the histogram is built.
- The text itself: `json::from_str` reads the caller's text without copying it (`NaN`, `Infinity` and
  `-Infinity` are replaced while it is read); `zip::read` reads one entry at a time, whole, and refuses an entry
  longer than the archive. The zip crate keeps an index of the archive's entries.

A histogram has at most `MAX_AXES` (64) axes and `MAX_CELLS` (2^28) cells, flow bins included; a dense storage
of that many cells is read only from a file that holds all its numbers. Measured: a 16 MB JSON file of one
`weighted_mean` histogram of 1,000,000 cells is read with a peak of 52 MB, whether its variances are numbers or
`NaN`; a 74 MB one whose numbers have 16 or 17 significant digits, with a peak of 110 MB.

Not implemented: the HDF5 form and the ROOT (RNTuple) form of the specification, which are out of scope; writing
sparse storages (they are written dense); reading compressed zip entries.

## ROOT histograms (feature `root`)

`Histogram::try_from` converts hep-root's `Histogram1D`, `Histogram2D`, `Histogram3D`, `AnyHistogram`, `Profile` and
`Profile2D`, laid out as uproot 5.7's `to_hist()` lays out the same object: regular or variable axes with
underflow and overflow (an axis with a label on every bin becomes `category_str`, without ROOT's underflow cell
along it); `weighted` storage when the histogram keeps `fSumw2`, otherwise `int` for the integer kinds and `double`
for `F` and `D`; `mean` or (with `fBinSumw2`) `weighted_mean` storage for a profile; the name and title in
`metadata`.

`root::to_root` makes an object for hep-root's writer, and `root::add` adds it to a `write::Directory`, as uproot 5.7
writes the same `hist` object, so that PyROOT reads the same from either file: `TH1L`, `TH2L`, `TH3L` for an `int`
storage, `TH1D` ... `TH3D` for `double` and (with `fSumw2`) `weighted`, `TProfile` and `TProfile2D` for `mean` and
`weighted_mean`; category axes as labelled bins, a boolean axis as two bins. Where uproot writes nothing (int
storages, 2D profiles, a profile axis without a flow bin), the object is the one that reads back through
`Histogram::try_from` as the same histogram. The `root` module says exactly what each conversion keeps, drops and
refuses, and where its file and uproot's differ.

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = RootFile::open(LocalFile::open("shapes.root")?)?;
    let h = hep_hist::Histogram::try_from(&file.histogram2d_at("bin1/mass_vs_pt")?)?;
    hep_hist::zip::write_file("shapes.zip", [("bin1/mass_vs_pt", &h)])?;
    // And back: a TH2D again, written by hep-root.
    let mut out = hep_root::write::Directory::new();
    hep_hist::root::add(&mut out, "mass_vs_pt", &h)?;
    out.write_file("copy.root", &hep_root::write::Options::default())?;
    Ok(())
}
```

`tests/vectors/README.md` says how every part is checked against uhi, boost-histogram, hist, ROOT and uproot.
Minimum Rust version: 1.87 (hep-root 0.4; zip is kept below 7.4, which needs 1.88).

Source: <https://gitlab.cern.ch/dgrove/hep-hist>. Licensed under the MIT license.
