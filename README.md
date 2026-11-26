# hep-hist

UHI histograms in pure Rust: hep-hist reads and writes the Scikit-HEP Unified Histogram Interface serialization,
the format `hist` and `boost-histogram` save histograms in, so that a Rust program hands histograms to Python and
takes them back without ROOT files. It implements `uhi_schema` 1 as uhi 1.2.1 specifies it (`docs/serialization.md`,
`histogram.schema.json` and `histograms.schema.json` of that release, the same on uhi's main branch on 2026-11-02),
in its JSON form and its zip form. With the `root` feature it converts the histograms and profiles
[`hep-root`](https://crates.io/crates/hep-root) reads into UHI histograms, and one-dimensional histograms back into
hep-root's writer.

A histogram holds its axes (`regular`, `variable`, `category_str`, `category_int`, `boolean`, each with its
underflow, overflow, circular or flow flags and its own `metadata` and `writer_info`), one storage (`int`,
`double`, `weighted`, `mean` or `weighted_mean`) and the histogram's `metadata` and `writer_info`. Every array of
the storage holds all cells, flow bins included, in row-major order (the last axis fastest), as hist's
`values(flow=True)` returns them. No filling or arithmetic is offered.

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
one. A histogram has at most 64 axes and 2^28 cells (2 GiB for one array), so a small file cannot ask for a large
allocation, and each `.npy` entry of an archive is read once at most. Malformed input is an error, never a panic.

Not implemented: the HDF5 form and the ROOT (RNTuple) form of the specification, which are out of scope; writing
sparse storages (they are written dense); reading compressed zip entries.

## ROOT histograms (feature `root`)

`Histogram::try_from` converts hep-root's `Histogram1D`, `Histogram2D`, `Histogram3D`, `AnyHistogram`, `Profile` and
`Profile2D`, laid out as uproot 5.7's `to_hist()` lays out the same object: regular or variable axes with
underflow and overflow (an axis with a label on every bin becomes `category_str`, without ROOT's underflow cell
along it); `weighted` storage when the histogram keeps `fSumw2`, otherwise `int` for the integer kinds and `double`
for `F` and `D`; `mean` or (with `fBinSumw2`) `weighted_mean` storage for a profile; the name and title in
`metadata`. `root::to_root` makes a `TH1D` for hep-root 0.3's writer from a one-dimensional histogram. The `root`
module says exactly what each conversion keeps, drops and refuses.

```rust,no_run
use hep_root::{LocalFile, RootFile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = RootFile::open(LocalFile::open("shapes.root")?)?;
    let h = hep_hist::Histogram::try_from(&file.histogram2d_at("bin1/mass_vs_pt")?)?;
    hep_hist::zip::write_file("shapes.zip", [("bin1/mass_vs_pt", &h)])?;
    Ok(())
}
```

`tests/vectors/README.md` says how every part is checked against uhi, boost-histogram, hist, ROOT and uproot.
Minimum Rust version: 1.87 (hep-root 0.3; zip is kept below 7.4, which needs 1.88).

Source: <https://gitlab.cern.ch/dgrove/hep-hist>. Licensed under the MIT license.
