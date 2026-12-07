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
- `filled.json` (25 kB) and `filled.zip` (45 kB): 37 `hist.Hist` histograms of every axis kind hist has (Regular,
  Variable, Integer, StrCategory, IntCategory, Boolean; log, sqrt and pow transforms; growing, circular, without
  some or all flow bins; named, labelled and neither) and every storage (Int64, Double, Weight, Mean, WeightedMean,
  AtomicInt64, Unlimited, and one written without its numbers), filled with pseudo-random samples and weights from a
  fixed seed, so that their numbers have 16 and 17 significant digits; hist's own metadata of each, as it writes it
  (`{"name": "pt", "label": ""}` for an axis without a label).
- `nan.json`: a `weighted_mean` histogram filled by boost-histogram, whose empty cell has the variance `NaN`.
- `hist.json`: a `hist.Hist` with a histogram and axis name and label, `Int64` storage, filled into every kind of
  bin.
- `sparse.json`, `sparse.zip`: sparse `double` (2D, filled flow bins) and `weighted_mean` storages, made by
  `uhi.io.to_sparse`.
- `other.json`: an empty (metadata-only) `mean` storage, and the single value of a histogram without axes given as a
  list of one.
- `dtypes.zip`: `.npy` arrays of `<f4`, `<i4`, `|u1`, `>i2` and `>f8`, and a Fortran-ordered array.
- `deflated.zip`: an archive written with `ZIP_DEFLATED`, read via hep-hist's pure-Rust Deflate (`zlib-rs`) support.

`tests/python.rs` reads all of them: the 95 histograms of both files equal the catalogue (axes, metadata and every
number), the 735 numbers of the filled set read from `filled.json` are bit for bit those of the `.npy` entries of
`filled.zip` (381 of them are not multiples of 1/1024), the others equal values worked out by hand, and the `.npy` entries hep-hist writes for the 158 arrays of
the one-dimensional histograms are byte for byte those `numpy.save` wrote.

## Written by Rust, checked by Python (not run by cargo)

    cargo run --example uhi_vectors -- write <dir>
    python tests/vectors/uhi_vectors.py check <dir>     # Python side
    cargo run --example uhi_vectors -- check <dir>

The example writes the catalogue as `rust.json` (named), `rust.zip` and `rust_single.json` (one histogram),
rewrites `python.json`, `python.zip`, `filled.json` and `filled.zip` as `copy.json`, `copy.zip`, `copy_filled.json`
and `copy_filled.zip`, and writes two histograms of `Axis::integer` axes as `rust_integer.json` and
`rust_integer.zip`. The check validates all five files with uhi's
own validator (`uhi.schema.validate(uhi.schema.load(...))`) and each of the 95 JSON entries of `rust.zip` as written
(`uhi.schema.validate_histogram`, paths in place of arrays); loads the 95 histograms of `rust.json` and of
`rust.zip` with uhi's reference readers, into `boost_histogram.Histogram` and into `hist.Hist`, and compares their
axes (types, flags, edges, categories, names and labels), metadata and every number (2,277 per file) with the
catalogue, exactly; compares the 95 histograms of `copy.json` and of `copy.zip` with Python's originals, writer_info
included, every value of the same JSON type (`0` is not `0.0`); compares the 37 histograms of `copy_filled.json`
and of `copy_filled.zip` with Python's `filled.json` and `filled.zip` bit for bit and type for type (837 numbers
each, the NumPy array elements and the scalars), and builds each into a `hist.Hist` equal to the one built from
Python's file (axis types, traits, edges, transforms, names and labels, storage type, every bit of the view,
metadata); checks that hist builds `rust_integer.*` with `hist.axis.Integer` axes; and writes boost-histogram's
serialization of what it read back as `back.json` and `back.zip`, which the example's `check` compares with the
catalogue (2,277 numbers each). Result on 2026-11-26: no difference anywhere. Built without serde_json's
`float_roundtrip`, the check reports 43 differences (numbers of `copy_filled.json` 1 ulp off); writing an Integer
axis's bounds as floats, it reports 34 (the bounds, and hist cannot build those histograms).
A changed number and a changed flag in Rust's files were each reported, as a check of the check.

## ROOT: `root_histograms.root`

`make_root_fixture.py` (ROOT side) wrote it with PyROOT, 9 kB: TH1D with and without `fSumw2`, TH1I, TH1F with
variable bins, a TH1D with labelled bins (and set underflow and overflow cells), TH2D with `fSumw2` and TH2F with a
variable axis without, TH3D with `fSumw2` and TH3I with variable bins on every axis without, a TProfile, a weighted
TProfile and a TProfile2D, each of a few explicit fills. `tests/root.rs` checks every conversion against the cells
those fills give, worked out by hand, and writes every one back through `root::add` and hep-root's writer and reads
it back as the same histogram (the labelled TH1D without its overflow cell, which is not written back).

`compare_with_uproot.py` (not run by cargo) compares hep-hist's conversion with uproot's `to_hist()`:

    cargo run --features root --example root_to_uhi -- tests/vectors/root_histograms.root <dir>
    python tests/vectors/compare_with_uproot.py uproot tests/vectors/root_histograms.root <dir>   # ROOT side
    python tests/vectors/compare_with_uproot.py compare <dir>                                     # Python side

Each JSON file the example wrote is validated with uhi's schema and loaded into `hist.Hist`, and compared with
uproot's `to_hist()` of the same object: axis types, edges, categories, names and labels, the histogram's name and
title, and every field of the storage view with flow bins (values, variances, counts, sums of weights), exactly.
`back.root`, every object written back by `root::add`, is read by uproot and compared with the originals (values,
variances, edges, the titles of the object and its axes; flow cells too, except along a labelled axis; a profile's
values and variances to 1e-12 relative, the rest exactly). Result on 2026-11-26, with hep-root 0.4.0 (unreleased)
and uproot 5.7.5: 11 objects and 12 written back, 826 numbers, no difference; TH1F, TH2F come back as TH1D, TH2D and
TH1I, TH3I as TH1L, TH3L, as the root module says. Not compared: the TProfile2D, which uproot 5.7.5 cannot convert (`NotImplementedError`), and which
`tests/root.rs` checks by hand. Noted, not failed: uproot's `to_hist()` leaves the histogram's own name and label
unset, so hep-hist's are compared with `fName` and `fTitle`; uproot gives `sum_of_weights_squared` as `Σw² / Neff`,
NaN in the 2 empty cells of the weighted TProfile where hep-hist gives `fBinSumw2`, 0.

The same comparison was run on hep-root's own test vector `<path to hep-root>/tests/vectors/objects.root` (TH1, TH2
and TH3 of every content kind, TProfile in every error mode, weighted and not), read in place: 26 objects and 5
written back, 958 numbers, no difference. There hep-hist refuses the four histograms with only some bins labelled,
which uproot cannot convert either (a broadcast error), and converts the eight TProfile2D, which uproot cannot; the
histogram with fills still in its buffer is refused by hep-root. With hep-root 0.4.0: 26 objects and 34 written
back, 2554 numbers, no difference.

## ROOT writing: the catalogue of `examples/uhi_to_root.rs`

`examples/uhi_to_root.rs` makes 38 synthetic histograms that cover what `root::to_root` decides: 1 to 3 axes;
regular, variable, string and integer category and boolean axes, with and without flow bins; int, double, weighted,
mean and weighted_mean storages, and empty ones; mean and weighted_mean storages of one, two, and three axes
(`TProfile`, `TProfile2D`, `TProfile3D`); and five it refuses (no axis, four axes, a reversed regular axis, a
category axis without categories, an int value an `f64` does not hold). `compare_root_writers.py` writes the same
histograms with uproot and compares what PyROOT reads:

    cargo run --features root --example uhi_to_root -- write <dir>     # catalogue.json, hephist.root
    python tests/vectors/compare_root_writers.py uproot <dir>          # ROOT side: uproot.root
    python tests/vectors/compare_root_writers.py compare <dir>         # ROOT side: PyROOT reads both
    cargo run --features root --example uhi_to_root -- back <dir>      # try_from of hephist.root

Result on 2026-11-26, hep-root 0.4.0 (unreleased), uproot 5.7.5, hist 2.10.1 (with the name and label set as hist
2.12 sets them), ROOT 6.38: hep-hist writes 31 and refuses 6; uproot writes 22 and refuses 15 (int storages,
profiles of two or three axes, a profile axis without a flow bin, empty storages, and the axes hep-hist refuses
too). On the 20 objects both write, 1349 fields (1146 numbers) compared; the differences are those the root module
lists: the title (label against name), uproot's `fTsumw2` and its centres of labelled axes in the statistics, the
alphanumeric bits, and for profiles uproot's x sums with flow cells, its NaN for cells of fewer than two fills and
its `fBinSumw2` of a `mean` storage. All 31 objects of hephist.root agree with the catalogue cell by cell (1365
numbers), their 194 statistics with `TH1::ResetStats`, and read back through `try_from` as the catalogue's
histograms (938 numbers; the 25 means of empty profile cells read back as 0, as documented).

## ROOT titles of histograms hist made: `compare_titles.py`

    cargo run --features root --example uhi_to_root -- filled <dir>   # filled.root from python/filled.json
    python tests/vectors/compare_titles.py <dir>                      # uproot writes uproot.root; titles compared

Result on 2026-11-26 with uproot 5.7.8, hist 2.12.1, boost-histogram 1.8.1, NumPy 2.5.5 (Python 3.13.12, an
environment with uproot): hep-hist writes 36 of the 37 histograms (it refuses the category axis without categories
of `growth_str_unfilled`, for which uproot writes a ROOT axis of 0 bins), uproot 27; of the 26 both write, 55 titles
(26 objects, 29 axes) compared, 49 equal. The 6 others are the documented difference: a histogram with a label is
titled with it by hep-hist, with its name by uproot. Every axis title agrees, hist's unlabelled axes (`{"name":
"pt", "label": ""}`) titled with their name. uproot refuses 10: int storages ("no TH1* subclasses correspond to
TArrayL", Int64 and AtomicInt64), a 2D mean, and a mean axis without underflow (a broadcast error).

## Sparse JSON, deflated ZIP, merging, and UHI-in-RNTuple: `verify_interop.py` & `verify_all.sh`

    cargo run --features root --example uhi_interop -- write <dir>
    python3 tests/vectors/verify_interop.py check <dir>
    cargo run --features root --example uhi_interop -- read <dir>

Or run all pure-Rust suites and every live cross-tool oracle in one command:

    ./tests/vectors/verify_all.sh

`verify_interop.py` validates Rust-written sparse JSON and deflated+sparse ZIP archives against the UHI 1.2.1 JSON
schemas and `uhi.io.zip.read`, checks `Histogram::add` on non-dyadic `WeightedMean` weights against
`boost-histogram`, reads Rust-written Format 1.0 UHI-in-RNTuples (dense, sparse+zlib, scalar, multi-directory) in
both `uhi.io.uproot.read` and `ROOT::RNTupleReader`, writes dense and sparse RNTuples back via both
`uhi.io.uproot.write` and `ROOT::RNTupleWriter`, and has `uhi_interop read` assert bit-exact round-trip equality in
Rust. See [`docs/verification.md`](../../docs/verification.md) for the full test matrix and public CI setup.
