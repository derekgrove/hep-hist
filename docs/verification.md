# Verification and Cross-Tool Oracles

Every test suite, committed Python/ROOT fixture, hostile-input mutation harness, and cross-tool oracle script is checked into this repository and shipped in the crates.io package so anyone can inspect and reproduce every check locally.

## 1. Pure-Rust test suites (no Python or ROOT required)

Run the full pure-Rust verification matrix:

```sh
cargo fmt --check
cargo test --all-targets --locked
cargo test --all-targets --all-features --locked
cargo test --doc --all-features --locked
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --all-features --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked
```

| Suite | File | What it verifies |
| :--- | :--- | :--- |
| Unit tests | `src/json.rs`, `src/npy.rs`, `src/tree.rs`, `src/zip.rs` | `.npy` versions 1.0/2.0/3.0 & non-zero minor rejection; `ArraySink` / flat RNTuple round-trips; `serde_json/arbitrary_precision` feature-unification compatibility; ZIP EOCD fast path, UTF-8 / CP437 / Info-ZIP Unicode path decoding of entry names |
| Core model & merging | [`tests/histogram.rs`](../tests/histogram.rs) | All 5 axis kinds, builders, accessors, coordinate/category bin lookups (regular, reversed, circular, variable, integer, category, boolean, `NaN`); `position` overflow safety; `Axis::integer(k, k)` vs `Axis::integer(5, 3)` validation; axis-order-independent `MAX_CELLS` checks; stride-optimized `select`; `Histogram::add` / `merge` (`uhi.io.ops.add`, checked `i64` overflow, Chan/West parallel variance with non-dyadic weights); `eq_bits` & `MetadataValue` ergonomics |
| JSON & `.npy` | [`tests/json.rs`](../tests/json.rs) | Single/named/`JsonFile` auto-detection, reader/writer/file/pretty APIs, UHI 1.2.1 sparse writing (`to_sparse`) across all 5 storages, multidimensional zero-extent round-trips, `> 2^53` mixed int/float precision + `-0.0` preservation, sparse `int` validation on compact slices, bit-exact `f64` round-trips, `NaN`/`Infinity`/`-Infinity` (texts with and without these words read the same), indented text whose strings look like JSON, and `at: reason` schema diagnostics |
| ZIP archives | [`tests/zip.rs`](../tests/zip.rs) | UHI entry layout, stored & pure-Rust Deflate (`zlib-rs`) round-trips, deterministic timestamps, sparse ZIP writing, CRC32 byte-flip rejection on stored & deflated `.npy`/`.json`, invalid & duplicate `.json` central-directory rejection, unsupported compression methods, selective `ZipReader` with corrupt siblings, all 4 streaming zip-bomb defenses for `.json` and `.npy` entries, repeated `.json` names in any encoding (UTF-8/CP437), with a comment, a prefix or more than 65,535 entries (ZIP64), and `.npy` shapes without cells |
| Python-written fixtures | [`tests/python.rs`](../tests/python.rs) | 95-histogram `boost-histogram` catalogue (JSON & ZIP), 37 filled `hist.Hist` bit-exact JSON-vs-`.npy` parity (735 numbers, 381 non-dyadic), `nan.json`, `sparse.json`/`sparse.zip`, `other.json`, `dtypes.zip` (`<f4`, `<i4`, `|u1`, `>i2`, `>f8`, Fortran order), `deflated.zip`, and byte-for-byte `numpy.save` parity |
| ROOT & UHI-in-RNTuple | [`tests/root.rs`](../tests/root.rs) | `TH1`–`TH3`, `TProfile`–`TProfile3D`, `THn*` (`NdHistogram`), `THnSparse*` (`SparseHistogram`), non-dyadic weighted profile numerical stability in both directions, $O(\text{bins})$ labelled axes, 1 GiB pre-allocation guard, and Format 1.0 UHI-in-RNTuple round-trips (all axis/storage types, dense/sparse/empty/scalar, compression, subdirectories, external `RVec`/numeric widths, non-UHI skipping, and malformed rejection); hostile bin counts, sparse coordinates, axes, array lengths and `"uhi"` payloads, each with its error |
| Hostile / malformed input | [`tests/malformed.rs`](../tests/malformed.rs) | Systematic truncation and byte-mutation fuzzing of JSON, stored ZIP, deflated ZIP, zip bombs, `.npy` headers/extreme shapes behind valid CRCs, and Format 1.0 UHI-in-RNTuple files + corrupted `"uhi"` payloads (verifying panic-free `Err` returns); and, with the exact error each gives, nesting of 200,000 levels, axis lengths whose product overflows, `.npy` headers that lie, sparse indices out of bounds or repeated, arrays of different lengths, edges out of order or not finite, and repeated categories |
| Doctests | `src/lib.rs`, `src/json.rs`, `src/zip.rs`, `src/root.rs`, `README.md` | Every runnable example in rustdoc and `README.md` compiled and executed |

## 2. Live cross-tool oracles (`verify_all.sh`)

When Python (`uhi[schema] >= 1.2.1`, `boost-histogram`, `hist`, `uproot`, `awkward`, `numpy`) and/or CERN ROOT 6.38 are available locally, one script runs both the Rust suite and every live cross-tool oracle:

```sh
./tests/vectors/verify_all.sh
```

If ROOT lives in a separate Python environment from `uhi`, pass both explicitly:

```sh
./tests/vectors/verify_all.sh --python /path/to/uhi/python --root-python /path/to/root/python
```

The oracle runner checks:
1. **`tests/vectors/uhi_vectors.py`**: validates Rust JSON/ZIP outputs against UHI 1.2.1 JSON Schema, loads all 95 catalogue + 37 filled + `Axis::integer` histograms into `boost-histogram` and `hist`, and verifies round-trips back into `hep-hist`.
2. **`tests/vectors/verify_interop.py`** (paired with `examples/uhi_interop.rs`): validates sparse JSON and deflated+sparse ZIP against UHI 1.2.1 schemas and `uhi.io.zip.read`, verifies non-dyadic `WeightedMean` merging against `boost-histogram`, verifies Rust-written Format 1.0 UHI-in-RNTuples (dense, sparse+zlib, scalar, multi-directory) in both `uhi.io.uproot.read` and `ROOT::RNTupleReader`, and verifies Rust reads back RNTuples written by both `uhi.io.uproot.write` and `ROOT::RNTupleWriter` bit-exact.
3. **`tests/vectors/compare_with_uproot.py`**, **`compare_root_writers.py`**, and **`compare_titles.py`**: compares classic ROOT conversion (`TH1`–`TH3`, `TProfile`–`TProfile3D`) cell-by-cell against `uproot` and PyROOT 6.38 (including `TH1::ResetStats`).

## 3. Public CI pipelines

- **GitHub Actions** ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)): runs the full Rust matrix (`fmt`, default & `--all-features` tests, doctests, `clippy -D warnings`, `rustdoc -D warnings`), **Rust 1.87 MSRV verification**, and `./tests/vectors/verify_all.sh --skip-cargo --prebuilt target/release/examples --require-oracles` inside the official CERN ROOT 6.38 container (`rootproject/root:6.38.00-ubuntu25.10`) on every push and pull request.
- **CERN GitLab CI** ([`.gitlab-ci.yml`](../.gitlab-ci.yml)): runs the same locked Rust matrix (`fmt`, default & `--all-features` tests, doctests, `clippy -D warnings`, `rustdoc -D warnings`), Rust 1.87 MSRV verification, and live CERN ROOT 6.38 + UHI 1.2+ oracle on every push.

See [`tests/vectors/README.md`](../tests/vectors/README.md) for fixture provenance and regeneration instructions.
