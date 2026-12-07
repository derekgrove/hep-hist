"""Cross-tool verification of sparse JSON, deflated+sparse ZIP, non-dyadic WeightedMean merging,
and Format 1.0 UHI-in-RNTuple files written by `examples/uhi_interop.rs`.

    cargo run --features root --example uhi_interop -- write <dir>
    python3 tests/vectors/verify_interop.py check <dir>     # uhi 1.2.1 + boost-histogram + uproot (+ ROOT if installed)
    python3 tests/vectors/verify_interop.py root <dir>      # ROOT-only pass (when ROOT lives in a separate env)
    cargo run --features root --example uhi_interop -- read <dir>
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def check_uhi(directory: Path) -> None:
    import uhi.io
    import uhi.io.json
    import uhi.io.zip

    raw_text = (directory / "sparse.json").read_text()
    raw_plain = json.loads(raw_text)

    # 1. Validate against uhi 1.2.1 JSON Schema when fastjsonschema is available.
    try:
        import uhi.schema

        uhi.schema.validate(uhi.schema.load(directory / "sparse.json"))
        with zipfile.ZipFile(directory / "deflated_sparse.zip") as zf:
            for name in zf.namelist():
                if name.endswith(".json"):
                    uhi.schema.validate_histogram(json.loads(zf.read(name)))
        print("  PASS uhi.schema validation (sparse.json and deflated_sparse.zip)")
    except ImportError:
        print("  NOTE fastjsonschema not installed; skipping JSON Schema validation")

    # 2. Verify sparse structure invariants.
    assert "index" in raw_plain["int"]["storage"]
    assert "index" in raw_plain["wm_sum"]["storage"]
    assert "index" not in raw_plain["scalar"]["storage"]
    assert list(raw_plain["empty"]["storage"].keys()) == ["type"]

    raw = json.loads(raw_text, object_hook=uhi.io.json.object_hook)
    rs_sum = uhi.io.from_sparse(raw["wm_sum"])
    rs_int = uhi.io.from_sparse(raw["int"])

    # 3. Verify non-dyadic WeightedMean merge against boost-histogram if installed.
    try:
        import boost_histogram as bh

        h_ref = bh.Histogram(bh.axis.Variable([0.0, 1.0, 4.0]), storage=bh.storage.WeightedMean())
        h_ref.fill([0.5, 0.5], sample=[10.0, 14.0], weight=[0.3, 0.7])
        h_ref.fill([2.0, 2.0, 2.0], sample=[10.0, 14.0, 20.0], weight=[0.3, 0.7, 0.5])
        ref_s = h_ref._to_uhi_()["storage"]
        for key in ["sum_of_weights", "sum_of_weights_squared", "values", "variances"]:
            np.testing.assert_allclose(rs_sum["storage"][key], ref_s[key], rtol=1e-14, equal_nan=True)
        print("  PASS boost-histogram exact match on non-dyadic WeightedMean merge")
    except ImportError:
        print("  NOTE boost-histogram not installed; skipping merge ground-truth check")

    # 4. Verify deflated + sparse ZIP archive via uhi.io.zip.read.
    with zipfile.ZipFile(directory / "deflated_sparse.zip") as zf:
        for name in ["int", "wm_sum", "scalar", "empty"]:
            got = uhi.io.from_sparse(uhi.io.zip.read(zf, name))
            exp = uhi.io.from_sparse(raw[name])
            for key in exp["storage"]:
                if key != "type":
                    np.testing.assert_array_equal(got["storage"][key], exp["storage"][key])
    print("  PASS uhi.io.zip.read on deflated+sparse ZIP")

    # 5. Verify Format 1.0 UHI-in-RNTuples via uproot + uhi.io.uproot and write back for Rust to read.
    import uhi.io.uproot
    import uproot

    with uproot.open(directory / "rnt_dense.root") as f:
        got = uhi.io.uproot.read(f, "wm_sum")
        for key in ["sum_of_weights", "sum_of_weights_squared", "values", "variances"]:
            np.testing.assert_array_equal(got["storage"][key], rs_sum["storage"][key])
    with uproot.open(directory / "rnt_sparse.root") as f:
        got = uhi.io.from_sparse(uhi.io.uproot.read(f, "h_int"))
        np.testing.assert_array_equal(got["storage"]["values"], rs_int["storage"]["values"])
    with uproot.open(directory / "rnt_scalar.root") as f:
        got = uhi.io.uproot.read(f, "scalar")
        assert float(got["storage"]["values"]) == 3.5 and float(got["storage"]["variances"]) == 1.25
    with uproot.open(directory / "rnt_multi.root") as f:
        got_sub = uhi.io.from_sparse(uhi.io.uproot.read(f, "sub/h_int"))
        np.testing.assert_array_equal(got_sub["storage"]["values"], rs_int["storage"]["values"])
        got_empty = uhi.io.uproot.read(f, "empty")
        assert list(got_empty["storage"].keys()) == ["type"]
    print("  PASS uhi.io.uproot.read on dense, sparse+zlib, scalar, and multi-dir RNTuples")

    with uproot.recreate(directory / "py_uproot_rnt.root") as f:
        uhi.io.uproot.write(f, "py_dense", rs_sum)
        uhi.io.uproot.write(f, "py_sparse", uhi.io.to_sparse(rs_sum))
    print("  PASS uhi.io.uproot.write generated py_uproot_rnt.root")


def check_root(directory: Path) -> None:
    import ROOT

    for fname, rname in [
        ("rnt_dense.root", "wm_sum"),
        ("rnt_sparse.root", "h_int"),
        ("rnt_scalar.root", "scalar"),
    ]:
        reader = ROOT.RNTupleReader.Open(rname, str(directory / fname))
        assert reader.GetNEntries() == 1
        entry = reader.CreateEntry()
        reader.LoadEntry(0, entry)
        meta = json.loads(str(entry["uhi"]))
        assert meta["uhi_schema"] == 1
        print(f"  PASS ROOT {ROOT.gROOT.GetVersion()} RNTupleReader read {fname}:{rname}")

    # Write a UHI-in-RNTuple using ROOT::RNTupleWriter directly for Rust to read back.
    reader = ROOT.RNTupleReader.Open("wm_sum", str(directory / "rnt_dense.root"))
    entry = reader.CreateEntry()
    reader.LoadEntry(0, entry)
    model = ROOT.RNTupleModel.Create()
    model.MakeField["std::string"]("uhi")
    fields = ["axis_0_edges", "sum_of_weights", "sum_of_weights_squared", "values", "variances"]
    for fld in fields:
        model.MakeField["std::vector<double>"](fld)
    with ROOT.RNTupleWriter.Recreate(model, "py_root_hist", str(directory / "py_root_rnt.root")) as w:
        e = w.CreateEntry()
        e["uhi"] = str(entry["uhi"])
        for fld in fields:
            vec = ROOT.std.vector["double"]()
            for x in entry[fld]:
                vec.push_back(float(x))
            e[fld] = vec
        w.Fill(e)
    print(f"  PASS ROOT {ROOT.gROOT.GetVersion()} RNTupleWriter generated py_root_rnt.root")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in {"check", "uhi", "root"}:
        sys.exit("usage: verify_interop.py check|uhi|root <dir>")
    cmd, directory = sys.argv[1], Path(sys.argv[2])
    if cmd in {"check", "uhi"}:
        check_uhi(directory)
    if cmd == "root":
        check_root(directory)
    elif cmd == "check":
        try:
            import ROOT  # noqa: F401

            check_root(directory)
        except ImportError:
            print("  NOTE PyROOT not installed in this environment; skipping ROOT RNTuple check")


if __name__ == "__main__":
    main()
