"""UHI files written by Python for hep-hist to read, and checks of the files hep-hist writes.

The catalogue below is also built by `tests/common/catalogue.rs`: every axis type with each flow setting
boost-histogram supports, in one, two and three dimensions and none, times the five storages, 95 histograms. Every
array's number at position k (row-major over all cells, flow bins included) is a simple function of k:

    int            values k + 1
    double         values (k + 1) / 2 - 2
    weighted       values (k + 1) / 2, variances (k + 1) / 4
    mean           counts k + 2, values (k + 1) / 2, variances (k + 1) / 4
    weighted_mean  sum_of_weights k + 2, sum_of_weights_squared (k + 2) / 2, values (k + 1) / 2, variances (k + 1) / 4

so every number is exact in binary, and so are boost-histogram's conversions of mean variances to sums of squared
deviations and back.

    python uhi_vectors.py make <dir>    # writes python.json, python.zip and the special files (see the README)
    python uhi_vectors.py check <dir>   # checks the files `cargo run --example uhi_vectors -- write <dir>` wrote

`check` fails (exit status 1) on any difference. It needs uhi (with its schema extra), boost-histogram, hist and
NumPy.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import boost_histogram as bh
import hist
import numpy as np
import uhi.io
import uhi.io.json
import uhi.io.zip
import uhi.schema


def regular(bins, lower, upper, underflow, overflow, circular=False):
    return {"type": "regular", "lower": lower, "upper": upper, "bins": bins, "underflow": underflow, "overflow": overflow, "circular": circular}


def variable(edges, underflow, overflow, circular=False):
    return {"type": "variable", "edges": edges, "underflow": underflow, "overflow": overflow, "circular": circular}


AXES = {
    "reg_uo": regular(3, 0.0, 3.0, True, True),
    "reg_u": regular(2, -1.0, 1.0, True, False),
    "reg_o": regular(2, 0.0, 1.0, False, True),
    "reg": regular(4, 0.0, 4.0, False, False),
    "reg_circ": regular(4, 0.0, 360.0, False, True, circular=True),
    "var_uo": variable([0.0, 1.0, 3.0, 6.0], True, True),
    "var": variable([0.5, 1.0], False, False),
    "var_circ": variable([0.0, 1.0, 2.5], False, True, circular=True),
    "str_flow": {"type": "category_str", "categories": ["a", "b", "c"], "flow": True},
    "str": {"type": "category_str", "categories": ["x"], "flow": False},
    "int_flow": {"type": "category_int", "categories": [3, -1, 7], "flow": True},
    "int": {"type": "category_int", "categories": [10, 20], "flow": False},
    "bool": {"type": "boolean"},
}
COMBOS = [[tag] for tag in AXES] + [
    ["reg_uo", "str_flow"],
    ["var_uo", "int"],
    ["bool", "reg_circ"],
    ["reg_uo", "var_uo", "int_flow"],
    ["str_flow", "bool", "reg_u"],
    [],
]
STORAGES = ["int", "double", "weighted", "mean", "weighted_mean"]


def extent(axis):
    t = axis["type"]
    if t == "regular":
        return axis["bins"] + axis["underflow"] + axis["overflow"]
    if t == "variable":
        return len(axis["edges"]) - 1 + axis["underflow"] + axis["overflow"]
    if t.startswith("category"):
        return len(axis["categories"]) + axis["flow"]
    return 2


def arrays(storage, shape):
    k = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
    if storage == "int":
        return {"values": (k + 1).astype(np.int64)}
    if storage == "double":
        return {"values": (k + 1) / 2 - 2}
    if storage == "weighted":
        return {"values": (k + 1) / 2, "variances": (k + 1) / 4}
    if storage == "mean":
        return {"counts": k + 2, "values": (k + 1) / 2, "variances": (k + 1) / 4}
    return {"sum_of_weights": k + 2, "sum_of_weights_squared": (k + 2) / 2, "values": (k + 1) / 2, "variances": (k + 1) / 4}


def catalogue():
    """(name, intermediate representation) of each histogram."""
    out = []
    for storage in STORAGES:
        for tags in COMBOS:
            axes = [dict(AXES[t], metadata={"name": t, "label": f"{t} axis"}) for t in tags]
            shape = tuple(extent(a) for a in axes)
            data = arrays(storage, shape)
            if not axes:
                data = {k: v.reshape(()) for k, v in data.items()}
            ir = {"uhi_schema": 1, "axes": axes, "storage": {"type": storage, **data}, "metadata": {"name": "_".join(tags) or "scalar"}}
            out.append((f"{storage}/{'__'.join(tags) or 'scalar'}", ir))
    return out


def same_array(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def compare(name, got, expected, *, with_writer_info=False):
    """Differences between two intermediate representations: axes, storage arrays and metadata, exactly."""
    errors = []
    if len(got["axes"]) != len(expected["axes"]):
        return [f"{name}: {len(got['axes'])} axes, expected {len(expected['axes'])}"]
    for i, (a, e) in enumerate(zip(got["axes"], expected["axes"])):
        keys = set(e) | set(a)
        if not with_writer_info:
            keys.discard("writer_info")
        for key in keys:
            va, ve = a.get(key), e.get(key)
            if key == "edges":
                ok = same_array(va, ve)
            elif key == "categories":
                ok = list(va) == list(ve)
            else:
                ok = va == ve
            if not ok:
                errors.append(f"{name}: axes[{i}].{key} is {va!r}, expected {ve!r}")
    gs, es = got["storage"], expected["storage"]
    if set(gs) != set(es):
        errors.append(f"{name}: storage keys {sorted(gs)}, expected {sorted(es)}")
    for key in set(gs) & set(es):
        if key == "type":
            ok = gs[key] == es[key]
        else:
            ok = same_array(gs[key], es[key]) and np.asarray(gs[key]).dtype.kind == np.asarray(es[key]).dtype.kind
        if not ok:
            errors.append(f"{name}: storage.{key} is {gs[key]!r}, expected {es[key]!r}")
    if got.get("metadata", {}) != expected.get("metadata", {}):
        errors.append(f"{name}: metadata {got.get('metadata')!r}, expected {expected.get('metadata')!r}")
    if with_writer_info and got.get("writer_info", {}) != expected.get("writer_info", {}):
        errors.append(f"{name}: writer_info {got.get('writer_info')!r}, expected {expected.get('writer_info')!r}")
    return errors


def dumps(data):
    return json.dumps(data, default=uhi.io.json.default)


def make(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    hists = {name: bh.Histogram(ir) for name, ir in catalogue()}
    (out / "python.json").write_text(dumps(hists))
    with zipfile.ZipFile(out / "python.zip", "w") as z:
        for name, h in hists.items():
            uhi.io.zip.write(z, name, h)

    # A single histogram filled by boost-histogram: empty weighted_mean cells have NaN variances.
    h = bh.Histogram(bh.axis.Regular(2, 0.0, 2.0, underflow=False, overflow=False), storage=bh.storage.WeightedMean())
    h.fill([0.5, 0.5], sample=[1.0, 3.0], weight=[1.0, 1.0])
    (out / "nan.json").write_text(dumps(h))

    # hist's names and labels, an Int64 storage filled, with underflow and overflow.
    h = hist.Hist(hist.axis.Regular(3, 0.0, 3.0, name="pt", label="p_T [GeV]"), name="jets", label="Jet p_T", storage=hist.storage.Int64())
    h.fill([-1.0, 0.5, 0.5, 2.5, 7.0])
    (out / "hist.json").write_text(dumps(h))

    # Sparse storages, as uhi.io.to_sparse makes them (weighted_mean: the NaN variances mark empty cells).
    ir = bh.Histogram(bh.axis.Regular(2, 0.0, 2.0), bh.axis.StrCategory(["a", "b"]), storage=bh.storage.Double())
    ir.fill([0.5, 1.5, 9.0], ["a", "b", "z"], weight=[2.0, 3.0, 4.0])
    wm = bh.Histogram(bh.axis.Variable([0.0, 1.0, 3.0], underflow=False), storage=bh.storage.WeightedMean())
    wm.fill([0.5, 0.5, 2.0], sample=[1.0, 3.0, 5.0], weight=[1.0, 1.0, 2.0])
    sparse = {"double_2d": uhi.io.to_sparse(ir._to_uhi_()), "weighted_mean": uhi.io.to_sparse(wm._to_uhi_())}
    (out / "sparse.json").write_text(dumps(sparse))
    with zipfile.ZipFile(out / "sparse.zip", "w") as z:
        for name, s in sparse.items():
            uhi.io.zip.write(z, name, s)

    # The other forms the specification allows: an empty (metadata-only) storage, the single value of a histogram
    # without axes as a list of one, and a single histogram stored as the whole file.
    other = {
        "empty": {"uhi_schema": 1, "axes": [AXES["var_uo"]], "storage": {"type": "mean"}},
        "scalar_list": {"uhi_schema": 1, "axes": [], "storage": {"type": "weighted", "values": [2.5], "variances": [1.5]}},
    }
    uhi.schema.validate(json.loads(dumps(other)))
    (out / "other.json").write_text(dumps(other))

    # Smaller and big-endian dtypes and Fortran order, which a reader must accept; axes of lengths (3, 4).
    k = np.arange(12).reshape(3, 4)
    dtypes = {
        "f4": ("double", {"values": (k / 4).astype("<f4")}),
        "i4": ("int", {"values": k.astype("<i4")}),
        "u1": ("int", {"values": k.astype("|u1")}),
        "i2be": ("int", {"values": (k - 6).astype(">i2")}),
        "f8be": ("weighted", {"values": (k / 2).astype(">f8"), "variances": np.asfortranarray(k / 8)}),
    }
    with zipfile.ZipFile(out / "dtypes.zip", "w") as z:
        for name, (storage, data) in dtypes.items():
            axes = [AXES["reg_u"], AXES["str_flow"]]
            uhi.io.zip.write(z, name, {"uhi_schema": 1, "axes": axes, "storage": {"type": storage, **data}})
    with zipfile.ZipFile(out / "dtypes.zip") as z:
        headers = {n: z.read(n)[:80] for n in z.namelist() if n.endswith(".npy")}
    assert b"'fortran_order': True" in headers["f8be_storage_variances.npy"], headers

    # A deflated archive, which hep-hist refuses (uhi writes stored entries).
    with zipfile.ZipFile(out / "deflated.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        uhi.io.zip.write(z, "h", hists["double/reg_uo"])

    for path in sorted(out.iterdir()):
        data = uhi.schema.load(path)
        uhi.schema.validate(data)
        print(f"{path.name}: {path.stat().st_size} bytes, schema valid")


def check(directory: Path):
    errors = []
    expected = dict(catalogue())
    counts = {}

    # 1. The schema, with uhi's own validator: whole files, and each zip entry's JSON as written (paths in it).
    for name in ["rust.json", "rust.zip", "rust_single.json", "copy.json", "copy.zip"]:
        uhi.schema.validate(uhi.schema.load(directory / name))
        counts[f"schema-valid file {name}"] = 1
    with zipfile.ZipFile(directory / "rust.zip") as z:
        for entry in z.namelist():
            if entry.endswith(".json"):
                uhi.schema.validate_histogram(json.loads(z.read(entry)))
                counts["schema-valid rust.zip JSON entries"] = counts.get("schema-valid rust.zip JSON entries", 0) + 1
            elif z.getinfo(entry).compress_type != zipfile.ZIP_STORED:
                errors.append(f"rust.zip: {entry} is compressed")

    # 2. Rust's files read by uhi's reference readers, then by boost-histogram and by hist.
    with (directory / "rust.json").open() as f:
        from_json = json.load(f, object_hook=uhi.io.json.object_hook)
    with zipfile.ZipFile(directory / "rust.zip") as z:
        from_zip = {n[:-5]: uhi.io.zip.read(z, n[:-5]) for n in z.namelist() if n.endswith(".json")}
    single = json.loads((directory / "rust_single.json").read_text(), object_hook=uhi.io.json.object_hook)
    errors += compare("rust_single.json", single, expected["weighted/reg_uo__var_uo__int_flow"])
    back = {}
    for source, read in [("rust.json", from_json), ("rust.zip", from_zip)]:
        if set(read) != set(expected):
            errors.append(f"{source}: histograms {sorted(set(read) ^ set(expected))} missing or unexpected")
        for name, ir in read.items():
            e = expected[name]
            errors += [f"{source} (uhi): {x}" for x in compare(name, ir, e)]
            b = bh.Histogram(ir)
            errors += [f"{source} (boost-histogram): {x}" for x in compare(name, b._to_uhi_(), e)]
            h = hist.Hist(ir)
            values = e["storage"]["values"]
            if not same_array(h.values(flow=True), values) or (h.name != e["metadata"]["name"]):
                errors.append(f"{source} (hist): {name} values {h.values(flow=True)!r} or name {h.name!r} differ")
            if "variances" in e["storage"] and e["storage"]["type"] == "weighted" and not same_array(h.variances(flow=True), e["storage"]["variances"]):
                errors.append(f"{source} (hist): {name} variances differ")
            if [ax.name for ax in h.axes] != [a["metadata"]["name"] for a in e["axes"]]:
                errors.append(f"{source} (hist): {name} axis names {[ax.name for ax in h.axes]}")
            for ax, a in zip(h.axes, e["axes"]):
                if a["type"] in ("regular", "variable"):
                    edges = np.asarray(ax.edges)
                    want = np.asarray(a["edges"]) if a["type"] == "variable" else np.linspace(a["lower"], a["upper"], a["bins"] + 1)
                    if not np.allclose(edges, want, rtol=0, atol=1e-12):
                        errors.append(f"{source} (hist): {name} edges {edges} != {want}")
            back[name] = b
            counts[f"histograms from {source} equal in uhi, boost-histogram and hist"] = counts.get(f"histograms from {source} equal in uhi, boost-histogram and hist", 0) + 1
            counts[f"numbers compared from {source}"] = counts.get(f"numbers compared from {source}", 0) + sum(
                np.asarray(v).size for k, v in e["storage"].items() if k != "type"
            )

    # 3. Python's own files as hep-hist read and rewrote them: everything kept, writer_info included.
    python = {name: bh.Histogram(ir)._to_uhi_() for name, ir in expected.items()}
    with (directory / "copy.json").open() as f:
        copied = json.load(f, object_hook=uhi.io.json.object_hook)
    with zipfile.ZipFile(directory / "copy.zip") as z:
        copied_zip = {n[:-5]: uhi.io.zip.read(z, n[:-5]) for n in z.namelist() if n.endswith(".json")}
    for source, read in [("copy.json", copied), ("copy.zip", copied_zip)]:
        for name, ir in read.items():
            errors += [f"{source}: {x}" for x in compare(name, ir, python[name], with_writer_info=True)]
            counts[f"Python histograms round-tripped through hep-hist ({source})"] = counts.get(f"Python histograms round-tripped through hep-hist ({source})", 0) + 1

    # 4. Rust's histograms written back by boost-histogram, for `cargo run --example uhi_vectors -- check`.
    (directory / "back.json").write_text(dumps(back))
    with zipfile.ZipFile(directory / "back.zip", "w") as z:
        for name, b in back.items():
            uhi.io.zip.write(z, name, b)

    for what, n in counts.items():
        print(f"{n:6}  {what}")
    for e in errors:
        print("ERROR", e)
    if errors:
        sys.exit(1)
    print("no differences")


if __name__ == "__main__":
    command, directory = sys.argv[1], Path(sys.argv[2])
    {"make": make, "check": check}[command](directory)
