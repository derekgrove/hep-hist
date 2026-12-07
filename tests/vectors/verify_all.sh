#!/usr/bin/env bash
# End-to-end verification script for hep-hist:
#   1. Pure-Rust test suites (default + --all-features), doctests, clippy, rustfmt, rustdoc.
#   2. Cross-tool oracles against uhi 1.2.1 (schema + zip + ops + uproot RNTuple),
#      boost-histogram, hist, uproot, and CERN ROOT 6.38 (TH1-TH3, TProfile-TProfile3D,
#      TH1::ResetStats, and Format 1.0 ROOT::RNTupleReader/RNTupleWriter).
#
# Usage:
#   ./tests/vectors/verify_all.sh
#   ./tests/vectors/verify_all.sh --skip-cargo --prebuilt target/release/examples --require-oracles
#   ./tests/vectors/verify_all.sh --python /path/to/uhi-python --root-python /path/to/root-python

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

SKIP_CARGO=0
PREBUILT=""
REQUIRE_ORACLES=0
PY_UHI="${PYTHON:-python3}"
PY_ROOT="${ROOT_PYTHON:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-cargo) SKIP_CARGO=1; shift ;;
        --prebuilt) PREBUILT="$2"; shift 2 ;;
        --require-oracles) REQUIRE_ORACLES=1; shift ;;
        --python) PY_UHI="$2"; shift 2 ;;
        --root-python) PY_ROOT="$2"; shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$PY_ROOT" ]]; then
    PY_ROOT="$PY_UHI"
fi

run_example() {
    local name="$1"; shift
    if [[ -n "$PREBUILT" && -x "$PREBUILT/$name" ]]; then
        "$PREBUILT/$name" "$@"
    else
        cargo run --quiet --locked --features root --example "$name" -- "$@"
    fi
}

if [[ "$SKIP_CARGO" -eq 0 ]]; then
    echo "=== 1. Pure-Rust tests, doctests, clippy, fmt, rustdoc ==="
    cargo fmt --check
    cargo test --all-targets --locked
    cargo test --all-targets --all-features --locked
    cargo test --doc --all-features --locked
    cargo clippy --all-targets --all-features --locked -- -D warnings
    cargo clippy --all-targets --locked -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features --locked
fi

has_py() {
    local py="$1"; shift
    "$py" -c "import $*" >/dev/null 2>&1
}

TMP="$(mktemp -d "${TMPDIR:-/tmp}/hep-hist-verify.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

echo "=== 2. UHI 1.2.1 / boost-histogram / hist JSON & ZIP oracle (uhi_vectors.py) ==="
if has_py "$PY_UHI" "uhi, uhi.schema, fastjsonschema, boost_histogram, hist, numpy"; then
    run_example uhi_vectors write "$TMP/vec"
    "$PY_UHI" tests/vectors/uhi_vectors.py check "$TMP/vec"
    run_example uhi_vectors check "$TMP/vec"
else
    msg="Skipping uhi_vectors.py (needs uhi[schema], boost-histogram, hist, numpy in $PY_UHI)"
    if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then echo "ERROR: $msg" >&2; exit 1; fi
    echo "NOTE: $msg"
fi

echo "=== 3. Sparse JSON, deflated+sparse ZIP, merge, and UHI-in-RNTuple oracle (verify_interop.py) ==="
if has_py "$PY_UHI" "uhi.io.uproot, uproot, numpy"; then
    run_example uhi_interop write "$TMP/interop"
    "$PY_UHI" tests/vectors/verify_interop.py uhi "$TMP/interop"
    if has_py "$PY_ROOT" "ROOT"; then
        "$PY_ROOT" tests/vectors/verify_interop.py root "$TMP/interop"
    elif [[ "$REQUIRE_ORACLES" -eq 1 ]]; then
        echo "ERROR: PyROOT required in $PY_ROOT for RNTuple oracle" >&2; exit 1
    fi
    run_example uhi_interop read "$TMP/interop"
else
    msg="Skipping verify_interop.py (needs uhi>=1.2, uproot, numpy in $PY_UHI)"
    if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then echo "ERROR: $msg" >&2; exit 1; fi
    echo "NOTE: $msg"
fi

echo "=== 4. ROOT classic histogram/profile oracle (compare_with_uproot, compare_root_writers, compare_titles) ==="
if has_py "$PY_ROOT" "ROOT, uproot, hist, boost_histogram"; then
    run_example root_to_uhi tests/vectors/root_histograms.root "$TMP/uproot_cmp"
    "$PY_ROOT" tests/vectors/compare_with_uproot.py uproot tests/vectors/root_histograms.root "$TMP/uproot_cmp"
    if has_py "$PY_UHI" "uhi.schema, fastjsonschema, hist, boost_histogram"; then
        "$PY_UHI" tests/vectors/compare_with_uproot.py compare "$TMP/uproot_cmp"
    fi

    run_example uhi_to_root write "$TMP/writers"
    "$PY_ROOT" tests/vectors/compare_root_writers.py uproot "$TMP/writers"
    "$PY_ROOT" tests/vectors/compare_root_writers.py compare "$TMP/writers"
    run_example uhi_to_root back "$TMP/writers"

    if has_py "$PY_UHI" "uproot, hist, uhi.io.json"; then
        run_example uhi_to_root filled "$TMP/titles"
        "$PY_UHI" tests/vectors/compare_titles.py "$TMP/titles"
    fi
else
    msg="Skipping ROOT writer/uproot oracles (needs ROOT, uproot, hist, boost-histogram in $PY_ROOT)"
    if [[ "$REQUIRE_ORACLES" -eq 1 ]]; then echo "ERROR: $msg" >&2; exit 1; fi
    echo "NOTE: $msg"
fi

echo "=== All requested hep-hist verifications passed ==="
