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

The second set, `filled()`, is made the way an analysis makes histograms: hist objects of every axis kind hist has
(Regular, Variable, Integer, StrCategory, IntCategory, Boolean; transformed, growing, circular, without flow bins;
named, labelled and neither) and every storage (Int64, Double, Weight, Mean, WeightedMean, AtomicInt64, Unlimited),
filled with pseudo-random samples and weights (a fixed seed), so that their numbers have 16 and 17 significant digits
and are not exact in binary fractions of few digits. It is written as filled.json and filled.zip, and `check`
compares hep-hist's rewrite of them with Python's originals bit for bit, JSON types included (`0` is not `0.0`), and
builds every one back into a `hist.Hist` equal to the original.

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


def filled():
    """(name, hist histogram) of the filled set."""
    rng = np.random.default_rng(20261126)
    n = 400
    x, y, z = rng.normal(1.0, 2.0, n), rng.exponential(1.5, n), rng.uniform(-3.0, 3.0, n)
    w = rng.uniform(0.2, 1.8, n)
    cats = rng.choice(["ee", "mumu", "emu", "other"], n)
    pdg = rng.choice([11, 13, 15, 22], n)
    passed = rng.random(n) > 0.3
    k = np.floor(y).astype(int)
    A, S, T = hist.axis, hist.storage, hist.axis.transform
    out = []

    def add(name, h, fill=None, **kw):
        if fill is not None:
            h.fill(*fill, **kw)
        out.append((name, h))

    for sname, st, kw in [("int", S.Int64(), {}), ("double", S.Double(), {"weight": w}), ("weight", S.Weight(), {"weight": w}),
                          ("mean", S.Mean(), {"sample": y}), ("wmean", S.WeightedMean(), {"sample": y, "weight": w})]:
        add(f"h1_{sname}", hist.Hist(A.Regular(12, -4.0, 6.0, name="x", label="x [GeV]"), storage=st, name=f"h1_{sname}", label=f"{sname}, one axis"), [x], **kw)
    add("named_only", hist.Hist(A.Regular(6, -3.0, 3.0, name="z"), storage=S.Double(), name="jets"), [z], weight=w)
    add("unnamed", hist.Hist(A.Regular(5, 0.0, 1.0), A.Regular(3, -3.0, 3.0), storage=S.Weight()), [y / 5, z], weight=w)
    add("variable", hist.Hist(A.Variable([-4.0, -1.0, 0.0, 0.5, 2.0, 6.0], name="xv", label="variable"), storage=S.Weight()), [x], weight=w)
    add("variable_circular", hist.Hist(A.Variable([0.0, 1.0, 2.5], circular=True, name="vc"), storage=S.Double()), [y], weight=w)
    add("noflow", hist.Hist(A.Regular(6, -3.0, 3.0, underflow=False, overflow=False, name="z"), storage=S.Double()), [z], weight=w)
    add("underflow_only", hist.Hist(A.Regular(6, -3.0, 3.0, overflow=False, name="z"), storage=S.Weight()), [z * 1.5], weight=w)
    add("overflow_only_mean", hist.Hist(A.Regular(4, 0.0, 4.0, underflow=False, name="ro"), storage=S.Mean()), [y], sample=x)
    add("circular", hist.Hist(A.Regular(8, 0.0, 2 * np.pi, circular=True, name="phi"), storage=S.Int64()), [z + 3])
    add("str_category", hist.Hist(A.StrCategory(["ee", "mumu", "emu"], name="channel", label="Channel"), storage=S.Weight()), [cats], weight=w)
    add("str_category_noflow", hist.Hist(A.StrCategory(["ee", "mumu", "emu", "other"], name="channel", flow=False), storage=S.Int64()), [cats])
    add("int_category", hist.Hist(A.IntCategory([11, 13, 15], name="pdg"), storage=S.Double()), [pdg], weight=w)
    add("boolean", hist.Hist(A.Boolean(name="pass"), storage=S.WeightedMean()), [passed], sample=x, weight=w)
    add("integer", hist.Hist(A.Integer(0, 6, name="njets"), storage=S.Int64()), [k])
    add("integer_noflow", hist.Hist(A.Integer(-2, 3, underflow=False, overflow=False, name="i"), storage=S.Double()), [np.floor(z).astype(int)], weight=w)
    add("integer_growth", hist.Hist(A.Integer(0, 4, growth=True, name="i"), storage=S.Int64()), [k])
    add("integer_circular", hist.Hist(A.Integer(0, 4, circular=True, name="i"), storage=S.Weight()), [k], weight=w)
    add("integer_2d", hist.Hist(A.Integer(0, 5, name="i"), A.Regular(3, 0.0, 6.0, name="y"), storage=S.Mean()), [k, y], sample=z)
    add("log", hist.Hist(A.Regular(8, 0.5, 60.0, transform=T.log, name="pt"), storage=S.Weight()), [np.abs(x) * 9 + 0.6], weight=w)
    add("sqrt", hist.Hist(A.Regular(8, 0.0, 36.0, transform=T.sqrt, name="q"), storage=S.Double()), [y * 5])
    add("pow", hist.Hist(A.Regular(8, 1.0, 27.0, transform=T.Pow(1 / 3), name="p"), storage=S.Int64()), [y * 5 + 1])
    add("growth_regular", hist.Hist(A.Regular(5, 0.0, 5.0, growth=True, name="g"), storage=S.Double()), [y], weight=w)
    add("growth_variable", hist.Hist(A.Variable([0.0, 1.0, 2.0, 4.0], growth=True, name="g"), storage=S.Double()), [y])
    add("growth_str", hist.Hist(A.StrCategory([], growth=True, name="g"), storage=S.Weight()), [cats], weight=w)
    add("growth_int", hist.Hist(A.IntCategory([], growth=True, name="g"), storage=S.Int64()), [pdg])
    add("growth_str_unfilled", hist.Hist(A.Regular(3, 0.0, 1.0, name="r"), A.StrCategory([], growth=True, name="g"), storage=S.Double()))
    add("atomic", hist.Hist(A.Regular(6, -3.0, 3.0, name="z"), storage=S.AtomicInt64()), [z])
    add("unlimited", hist.Hist(A.Regular(6, -3.0, 3.0, name="z"), storage=S.Unlimited()), [z], weight=w)
    add("three_axes", hist.Hist(A.Regular(4, -4.0, 6.0, name="x"), A.Variable([0.0, 0.5, 1.5, 4.0, 10.0], name="y"), A.Boolean(name="pass"),
                                storage=S.Weight(), name="h3", label="three axes"), [x, y, passed], weight=w)
    add("empty_weighted_mean", hist.Hist(A.Regular(3, 0.0, 1.0, name="e"), storage=S.WeightedMean()))
    add("single_fills", hist.Hist(A.Regular(6, 0.0, 6.0, name="k"), storage=S.Mean()), [[0.5, 1.5, 1.6, 4.2]], sample=[2.0, 3.0, 5.0, -1.0])
    meta = hist.Hist(A.Regular(2, 0.0, 1.0, name="m", label="meta axis"), storage=S.Double(), name="meta", label="with metadata")
    meta.fill(x[:9] / 4, weight=w[:9])
    meta.lumi, meta.year, meta.blind, meta.tag = 138.0 / 7, 2018, True, "v1"
    out.append(("meta", meta))
    return out


def filled_irs():
    """The filled set as intermediate representations, and one without its storage's numbers."""
    irs = {name: h._to_uhi_() for name, h in filled()}
    structure = hist.Hist(hist.axis.Regular(4, 0.0, 1.0, name="s"), storage=hist.storage.Weight())
    irs["structure_only"] = bh.serialization.to_uhi(structure, keep_storage=False)
    return irs


def same_ir(a, b, where, errors, counts):
    """a and b equal, as JSON types: the same keys, lists, strings and booleans, ints equal and of type int, floats
    the same bits (NaN equal to NaN), arrays of the same shape, dtype kind and bits."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                # An empty metadata object is left out by hep-hist, as uhi leaves it out.
                if not (k == "metadata" and a.get(k, {}) == {} and b.get(k, {}) == {}):
                    errors.append(f"{where}.{k}: only in {'the copy' if k not in a else 'the original'}")
            else:
                same_ir(a[k], b[k], f"{where}.{k}", errors, counts)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        counts["numbers"] += a.size
        if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
            errors.append(f"{where}: shape {a.shape} {a.dtype}, original {b.shape} {b.dtype}")
        elif a.dtype.kind == "f":
            bits = a.astype("<f8").view("<u8") != b.astype("<f8").view("<u8")
            bits &= ~(np.isnan(a) & np.isnan(b))
            if bits.any():
                errors.append(f"{where}: {int(bits.sum())} numbers differ, first {a[bits][0]!r}, original {b[bits][0]!r}")
        elif not np.array_equal(a, b):
            errors.append(f"{where}: {a!r}, original {b!r}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errors.append(f"{where}: {len(a)} elements, original {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            same_ir(x, y, f"{where}[{i}]", errors, counts)
    elif type(a) is not type(b):
        errors.append(f"{where}: {a!r} ({type(a).__name__}), original {b!r} ({type(b).__name__})")
    elif isinstance(a, float):
        counts["numbers"] += 1
        if not (np.float64(a).view(np.uint64) == np.float64(b).view(np.uint64) or (a != a and b != b)):
            errors.append(f"{where}: {a!r}, original {b!r}")
    elif a != b:
        errors.append(f"{where}: {a!r}, original {b!r}")


def same_hist(a, b):
    """Whether two hist histograms are equal: axes (types, traits, edges, categories, metadata), storage type, the
    view's bits flow bins included, and the histogram's metadata."""
    if type(a.storage_type) is not type(b.storage_type) and a.storage_type is not b.storage_type:
        return f"storage {a.storage_type} and {b.storage_type}"
    if len(a.axes) != len(b.axes):
        return "axis counts"
    for i, (x, y) in enumerate(zip(a.axes, b.axes)):
        if type(x) is not type(y) or x != y or x.traits != y.traits or (x.name, x.label) != (y.name, y.label):
            return f"axes[{i}]: {x!r} and {y!r}"
        if getattr(x, "transform", None) != getattr(y, "transform", None):
            return f"axes[{i}] transforms"
    va, vb = a.view(flow=True), b.view(flow=True)
    if va.dtype != vb.dtype or va.shape != vb.shape:
        return f"views {va.dtype} {va.shape} and {vb.dtype} {vb.shape}"
    for f in va.dtype.names or [None]:
        p, q = (va[f], vb[f]) if f else (va, vb)
        p, q = np.asarray(p), np.asarray(q)
        if p.dtype.kind == "f":
            if not np.array_equal(p.view(np.uint64), q.view(np.uint64)) and not np.array_equal(p, q, equal_nan=True):
                return f"view {f} differs"
        elif not np.array_equal(p, q):
            return f"view {f} differs"
    if (a.name, a.label) != (b.name, b.label) or {k: v for k, v in a.__dict__.items()} != {k: v for k, v in b.__dict__.items()}:
        return f"metadata {a.__dict__} and {b.__dict__}"
    return None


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
                ok = va == ve and type(va) is type(ve)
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

    # The filled set: numbers that are not short binary fractions, and every axis kind and storage of hist.
    irs = filled_irs()
    (out / "filled.json").write_text(dumps(irs))
    with zipfile.ZipFile(out / "filled.zip", "w") as z:
        for name, ir in irs.items():
            uhi.io.zip.write(z, name, ir)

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

    # 4. The filled set as hep-hist read and rewrote it (copy_filled.json from filled.json, copy_filled.zip from
    #    filled.zip): bit for bit and type for type, and built back into hist histograms equal to Python's.
    python_dir = Path(__file__).parent / "python"
    with (python_dir / "filled.json").open() as f:
        original = json.load(f, object_hook=uhi.io.json.object_hook)
    with zipfile.ZipFile(python_dir / "filled.zip") as z:
        original_zip = {n[:-5]: uhi.io.zip.read(z, n[:-5]) for n in z.namelist() if n.endswith(".json")}
    with (directory / "copy_filled.json").open() as f:
        copy_json = json.load(f, object_hook=uhi.io.json.object_hook)
    with zipfile.ZipFile(directory / "copy_filled.zip") as z:
        copy_zip = {n[:-5]: uhi.io.zip.read(z, n[:-5]) for n in z.namelist() if n.endswith(".json")}
    for source, copies, originals in [("copy_filled.json", copy_json, original), ("copy_filled.zip", copy_zip, original_zip)]:
        if set(copies) != set(originals):
            errors.append(f"{source}: histograms {sorted(set(copies) ^ set(originals))} missing or unexpected")
        tally = {"numbers": 0}
        for name in sorted(set(copies) & set(originals)):
            got, want = dict(copies[name]), dict(originals[name])
            # The top-level writer_info is kept, so it is compared too.
            same_ir(got, want, f"{source} {name}", errors, tally)
            try:
                difference = same_hist(hist.Hist(got), hist.Hist(want))
            except Exception as e:  # noqa: BLE001 - every failure is reported
                difference = f"hist cannot build it: {type(e).__name__}: {e}"
            if difference:
                errors.append(f"{source} {name} (hist): {difference}")
            else:
                counts[f"filled histograms from {source} built by hist, equal to Python's"] = counts.get(f"filled histograms from {source} built by hist, equal to Python's", 0) + 1
        counts[f"numbers of {source} equal to Python's, bit for bit"] = tally["numbers"]
    # The two originals hold the same numbers: JSON text and .npy bytes.
    tally = {"numbers": 0}
    for name in original:
        same_ir(dict(original[name]), dict(original_zip[name]), f"filled.json against filled.zip {name}", errors, tally)

    # 5. Histograms made in Rust with Axis::integer: hist.axis.Integer in Python.
    with (directory / "rust_integer.json").open() as f:
        integer = json.load(f, object_hook=uhi.io.json.object_hook)
    with zipfile.ZipFile(directory / "rust_integer.zip") as z:
        integer_zip = {n[:-5]: uhi.io.zip.read(z, n[:-5]) for n in z.namelist() if n.endswith(".json")}
    for source, read in [("rust_integer.json", integer), ("rust_integer.zip", integer_zip)]:
        for name, ir in read.items():
            try:
                h = hist.Hist(ir)
            except Exception as e:  # noqa: BLE001 - every failure is reported
                errors.append(f"{source} {name}: hist cannot build it: {type(e).__name__}: {e}")
                continue
            want = {"integer": (hist.axis.Integer(-2, 3, name="n"),), "integer_2d": (hist.axis.Integer(0, 4, name="i"), hist.axis.Integer(-5, -2, name="j"))}[name]
            # Compared as hist compares axes, but for the metadata: hist's constructor adds an empty label.
            if len(h.axes) != len(want) or any(type(x) is not hist.axis.Integer or x.name != y.name or x.traits != y.traits
                                               or not np.array_equal(x.edges, y.edges) for x, y in zip(h.axes, want)):
                errors.append(f"{source} {name}: axes {list(h.axes)!r}, expected {want!r}")
            elif not np.array_equal(h.values(flow=True), np.arange(h.values(flow=True).size).reshape(h.axes.extent)):
                errors.append(f"{source} {name}: values {h.values(flow=True)!r}")
            else:
                counts[f"histograms of {source} with hist.axis.Integer axes"] = counts.get(f"histograms of {source} with hist.axis.Integer axes", 0) + 1

    # 6. Rust's histograms written back by boost-histogram, for `cargo run --example uhi_vectors -- check`.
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
