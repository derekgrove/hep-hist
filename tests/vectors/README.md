# Test vectors

Every file here is synthetic and made by a script next to it. Versions used:

- Python side (uhi, hist): Python 3.13.18, uhi 1.2.1 (with its `schema` extra, fastjsonschema 2.22.3),
  boost-histogram 1.8.1, hist 2.12.1, NumPy 2.5.5, in a virtual environment of their own.
- ROOT side: ROOT 6.38.04 with PyROOT, uproot 5.7.5, hist 2.10.1, boost-histogram 1.7.1, NumPy 2.4.2 (Python
  3.13.12). The two environments are combined through files.

## Written by Python: `python/`

`uhi_vectors.py make python` (2026-11-26, Python side) wrote:

- `python.json` (51 kB) and `python.zip` (141 kB): the catalogue of 95 histograms described in the script and built
  the same way by `tests/common/catalogue.rs`: every axis type with each flow setting boost-histogram supports
  (regular with underflow and overflow, either, neither, circular; variable with both, neither, circular; string and
  integer categories with and without the flow bin; boolean), in one dimension (13), two (3) and three (2) and
  none (1), times the five storages, each array's number at position k a simple function of k, exact in binary.
  boost-histogram wrote them through `uhi.io.json.default` and `uhi.io.zip.write`; the zip holds Fortran-ordered
  arrays, as boost-histogram returns them.
- `nan.json`: a `weighted_mean` histogram filled by boost-histogram, whose empty cell has the variance `NaN`.
- `hist.json`: a `hist.Hist` with a histogram and axis name and label, `Int64` storage, filled into every kind of
  bin.
- `sparse.json`, `sparse.zip`: sparse `double` (2D, filled flow bins) and `weighted_mean` storages, made by
  `uhi.io.to_sparse`.
- `other.json`: an empty (metadata-only) `mean` storage, and the single value of a histogram without axes given as a
  list of one.
- `dtypes.zip`: `.npy` arrays of `<f4`, `<i4`, `|u1`, `>i2` and `>f8`, and a Fortran-ordered array.
- `deflated.zip`: an archive written with `ZIP_DEFLATED`, which hep-hist refuses by name.

`tests/python.rs` reads all of them: the 95 histograms of both files equal the catalogue (axes, metadata and every
number), the others equal values worked out by hand, and the `.npy` entries hep-hist writes for the 158 arrays of
the one-dimensional histograms are byte for byte those `numpy.save` wrote.

## Written by Rust, checked by Python (not run by cargo)

    cargo run --example uhi_vectors -- write <dir>
    python tests/vectors/uhi_vectors.py check <dir>     # Python side
    cargo run --example uhi_vectors -- check <dir>

The example writes the catalogue as `rust.json` (named), `rust.zip` and `rust_single.json` (one histogram), and
rewrites `python.json` and `python.zip` as `copy.json` and `copy.zip`. The check validates all five files with uhi's
own validator (`uhi.schema.validate(uhi.schema.load(...))`) and each of the 95 JSON entries of `rust.zip` as written
(`uhi.schema.validate_histogram`, paths in place of arrays); loads the 95 histograms of `rust.json` and of
`rust.zip` with uhi's reference readers, into `boost_histogram.Histogram` and into `hist.Hist`, and compares their
axes (types, flags, edges, categories, names and labels), metadata and every number (2,277 per file) with the
catalogue, exactly; compares the 95 histograms of `copy.json` and of `copy.zip` with Python's originals, writer_info
included; and writes boost-histogram's serialization of what it read back as `back.json` and `back.zip`, which the
example's `check` compares with the catalogue (2,277 numbers each). Result on 2026-11-26: no difference anywhere.
A changed number and a changed flag in Rust's files were each reported, as a check of the check.

## ROOT: `root_histograms.root`

`make_root_fixture.py` (ROOT side) wrote it with PyROOT, 9 kB: TH1D with and without `fSumw2`, TH1I, TH1F with
variable bins, a TH1D with labelled bins (and set underflow and overflow cells), TH2D with `fSumw2` and TH2F with a
variable axis without, TH3D with `fSumw2` and TH3I with variable bins on every axis without, a TProfile, a weighted
TProfile and a TProfile2D, each of a few explicit fills. `tests/root.rs` checks every conversion against the cells
those fills give, worked out by hand, and writes the four one-dimensional histograms hep-root writes back through
`hep_root::write` and reads them back unchanged.

`compare_with_uproot.py` (not run by cargo) compares hep-hist's conversion with uproot's `to_hist()`:

    cargo run --features root --example root_to_uhi -- tests/vectors/root_histograms.root <dir>
    python tests/vectors/compare_with_uproot.py uproot tests/vectors/root_histograms.root <dir>   # ROOT side
    python tests/vectors/compare_with_uproot.py compare <dir>                                     # Python side

Each JSON file the example wrote is validated with uhi's schema and loaded into `hist.Hist`, and compared with
uproot's `to_hist()` of the same object: axis types, edges, categories, names and labels, the histogram's name and
title, and every field of the storage view with flow bins (values, variances, counts, sums of weights), exactly.
`back.root`, the one-dimensional histograms written back by `root::to_root`, is read by uproot and compared with the
originals (values, variances, edges, titles). Result on 2026-11-26: 11 objects and 4 written back, 406 numbers, no
difference. Not compared: the TProfile2D, which uproot 5.7.5 cannot convert (`NotImplementedError`), and which
`tests/root.rs` checks by hand. Noted, not failed: uproot's `to_hist()` leaves the histogram's own name and label
unset, so hep-hist's are compared with `fName` and `fTitle`; uproot gives `sum_of_weights_squared` as `Σw² / Neff`,
NaN in the 2 empty cells of the weighted TProfile where hep-hist gives `fBinSumw2`, 0.

The same comparison was run on hep-root's own test vector `<path to hep-root>/tests/vectors/objects.root` (TH1, TH2
and TH3 of every content kind, TProfile in every error mode, weighted and not), read in place: 26 objects and 5
written back, 958 numbers, no difference. There hep-hist refuses the four histograms with only some bins labelled,
which uproot cannot convert either (a broadcast error), and converts the eight TProfile2D, which uproot cannot; the
histogram with fills still in its buffer is refused by hep-root.
