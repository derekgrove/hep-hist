"""Compares hep-hist's conversion of ROOT histograms with uproot's `to_hist()`, through files, in two steps:

    # 1. With ROOT and uproot (5.7) in the environment: uproot's view of every histogram and profile of the file
    #    (as uproot's to_hist() gives it), and of back.root (each written back by hep-hist's root::add).
    cargo run --features root --example root_to_uhi -- <path to file.root> <dir>
    python compare_with_uproot.py uproot <path to file.root> <dir>

    # 2. With uhi and hist: each <dir>/<name>.json loaded into hist.Hist, against what uproot gave.
    python compare_with_uproot.py compare <dir>

Compared exactly (NaN equal to NaN), flow bins included: the axis types, edges and categories, the axis names and
labels, the histogram's name and label (against fName and fTitle, since uproot's to_hist() leaves them unset), and every field of the storage view (value and variance; count, value
and variance for a mean storage; sum_of_weights, sum_of_weights_squared, value and variance for a weighted mean).
Two differences are expected and counted rather than failed: uproot gives sum_of_weights_squared as
sum_of_weights^2 / effective entries, which is fBinSumw2 up to rounding and NaN for an empty cell, where hep-hist
takes fBinSumw2 itself. Objects only one side converts are listed, not compared: uproot 5.7.5 cannot convert a
TProfile2D (its to_boost raises NotImplementedError) nor an axis with only some bins labelled, which hep-hist
refuses too.

back.root is compared with the original file object by object, as uproot reads both: the class, the values and
variances (flow cells included, except along a labelled axis, whose flow cells hep-hist does not write back, as
uproot writes a category axis), the edges, and the titles of the object and its axes. A profile's values and
variances, which ROOT derives from the sums it stores, are compared to 1e-12 relative; the rest exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

FIELDS = {
    "Double": ["value"],
    "Int64": ["value"],
    "Weight": ["value", "variance"],
    "Mean": ["count", "value", "variance"],
    "WeightedMean": ["sum_of_weights", "sum_of_weights_squared", "value", "variance"],
}


def describe(h):
    """Axes, names and storage fields of a hist.Hist, as JSON-compatible lists."""
    import boost_histogram as bh

    storage = type(h.storage_type()).__name__ if not isinstance(h.storage_type, type) else h.storage_type.__name__
    view = h.view(flow=True)
    fields = {}
    for f in FIELDS[storage]:
        a = np.asarray(view if f == "value" and storage in ("Double", "Int64") else getattr(view, f), dtype=np.float64)
        fields[f] = a.tolist()
    axes = []
    for ax in h.axes:
        if isinstance(ax, bh.axis.StrCategory):
            axes.append({"type": "category_str", "categories": list(ax), "flow": bool(ax.traits.overflow)})
        elif isinstance(ax, bh.axis.Regular):
            axes.append({"type": "regular", "edges": ax.edges.tolist(), "underflow": ax.traits.underflow, "overflow": ax.traits.overflow})
        else:
            axes.append({"type": type(ax).__name__, "edges": ax.edges.tolist(), "underflow": ax.traits.underflow, "overflow": ax.traits.overflow})
        axes[-1].update(name=ax.name, label=ax.label)
    return {"name": h.name, "label": h.label, "storage": storage, "axes": axes, "fields": fields}


def uproot_step(root_file: Path, directory: Path):
    import uproot

    out, skipped = {}, []
    with uproot.open(root_file) as f:
        for path, cls in f.classnames(recursive=True, cycle=False).items():
            if cls.startswith(("TH1", "TH2", "TH3", "TProfile")):
                try:
                    d = describe(f[path].to_hist())
                    # uproot's to_hist() does not carry the histogram's own name and title: compare with fName, fTitle.
                    d.update(name=f[path].member("fName"), label=f[path].member("fTitle"), hist_name=d["name"])
                    out[path.replace("/", "__")] = d
                except Exception as e:  # uproot 5.7.5 has no to_hist() for a TProfile2D, none for partial labels
                    skipped.append(f"{path} ({cls}): {type(e).__name__}: {e}")
    back = {}
    with uproot.open(root_file) as original, uproot.open(directory / "back.root") as written:
        for name in written.keys(cycle=False):
            o, w = original[name.replace("__", "/")], written[name]
            n = len(o.axes)
            flow = not any(o.axis(i).labels() for i in range(n))
            back[name] = {
                "class": [o.classname, w.classname],
                "profile": o.classname.startswith("TProfile"),
                "values": [np.asarray(o.values(flow=flow)).tolist(), np.asarray(w.values(flow=flow)).tolist()],
                "variances": [np.asarray(o.variances(flow=flow)).tolist(), np.asarray(w.variances(flow=flow)).tolist()],
                "edges": [[o.axis(i).edges(flow=False).tolist() for i in range(n)], [w.axis(i).edges(flow=False).tolist() for i in range(n)]],
                "titles": [[o.title] + [o.axis(i).member("fTitle") for i in range(n)], [w.title] + [w.axis(i).member("fTitle") for i in range(n)]],
            }
    (directory / "uproot.json").write_text(json.dumps({"to_hist": out, "back": back, "skipped": skipped}))
    print(f"{len(out)} objects read by uproot, {len(back)} written back; not converted by uproot: {skipped}")


def same(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def compare_step(directory: Path):
    import hist
    import uhi.io.json
    import uhi.schema

    data = json.loads((directory / "uproot.json").read_text())
    errors, notes, numbers = [], [], 0
    if any(want["hist_name"] is None for want in data["to_hist"].values()):
        notes.append("uproot's to_hist() gives no histogram name or label (None); hep-hist's are compared with fName and fTitle")
    ours = {p.stem for p in directory.glob("*.json") if p.name != "uproot.json"}
    for name in sorted(ours - set(data["to_hist"])):
        notes.append(f"converted by hep-hist, not by uproot: {name}")
    for name in sorted(set(data["to_hist"]) - ours):
        notes.append(f"converted by uproot, not by hep-hist (see root_to_uhi's output for why): {name}")
    for name, want in data["to_hist"].items():
        if name not in ours:
            continue
        text = (directory / f"{name}.json").read_text()
        uhi.schema.validate(json.loads(text))
        got = describe(hist.Hist(json.loads(text, object_hook=uhi.io.json.object_hook)))
        for key in ["name", "label", "storage", "axes"]:
            if got[key] != want[key]:
                errors.append(f"{name}: {key} {got[key]!r}, uproot {want[key]!r}")
        for f, w in want["fields"].items():
            g = np.asarray(got["fields"][f])
            w = np.asarray(w)
            numbers += w.size
            if same(g, w):
                continue
            if f == "sum_of_weights_squared" and g.shape == w.shape:
                empty = np.isnan(w) & (g == 0)
                close = np.isclose(g, w, rtol=1e-15, atol=0)
                if np.all(empty | close):
                    notes.append(f"{name}: sum_of_weights_squared: {int(empty.sum())} empty cells NaN in uproot and 0 here, "
                                 f"{int((close & (g != w)).sum())} cells within 1e-15 (largest difference {np.nanmax(np.abs(g - w)):.3g})")
                    continue
            errors.append(f"{name}: {f} {g.tolist()} , uproot {w.tolist()}")
        print(f"{name}: {want['storage']}, {len(want['axes'])} axes, compared")
    classes = {}
    for name, b in data["back"].items():
        classes.setdefault(tuple(b["class"]), []).append(name)
        for key in ["values", "variances", "edges", "titles"]:
            original, written = b[key]
            if key == "titles":
                ok = original == written
            elif key == "edges":
                ok = len(original) == len(written) and all(same(x, y) for x, y in zip(original, written))
            elif b["profile"]:
                x, y = np.asarray(original, dtype=np.float64), np.asarray(written, dtype=np.float64)
                ok = x.shape == y.shape and np.allclose(y, x, rtol=1e-12, atol=0, equal_nan=True)
            else:
                ok = same(original, written)
            if not ok:
                errors.append(f"back.root {name}: {key} {written} , original {original}")
        numbers += 2 * np.asarray(b["values"][0]).size
    for (o, w), names in sorted(classes.items()):
        if o != w:
            notes.append(f"written back as {w}, read as {o}: {', '.join(names)}")
    compared = len(set(data["to_hist"]) & ours)
    print(f"{compared} histograms and {len(data['back'])} written back compared, {numbers} numbers")
    for n in notes + [f"uproot cannot convert: {s}" for s in data["skipped"]]:
        print("NOTE", n)
    for e in errors:
        print("ERROR", e)
    if errors:
        sys.exit(1)
    print("no differences")


if __name__ == "__main__":
    if sys.argv[1] == "uproot":
        uproot_step(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        compare_step(Path(sys.argv[2]))
