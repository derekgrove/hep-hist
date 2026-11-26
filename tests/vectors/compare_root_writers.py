"""Compares hep-hist's ROOT writer with uproot's on the catalogue of examples/uhi_to_root.rs (not run by cargo).

    cargo run --features root --example uhi_to_root -- write <dir>
    python compare_root_writers.py uproot <dir>    # ROOT side: uproot 5.7 writes <dir>/uproot.root
    python compare_root_writers.py compare <dir>   # ROOT side: PyROOT reads both files
    cargo run --features root --example uhi_to_root -- back <dir>

`uproot` builds each histogram of <dir>/catalogue.json as a `hist.Hist` and writes it with uproot under its name,
noting in <dir>/uproot.txt each one uproot refuses. The hist installed beside ROOT (2.10) does not read a
histogram's `name` and `label` from the metadata, as hist 2.12 does; they are set from the metadata, so the object is
the one hist 2.12 makes.

`compare` also compares each object of hephist.root with the histogram of catalogue.json it was made from (per
cell: content and error, and for a profile entries, fSumw2 and fBinSumw2), by the rules of the root module. It reads
every object of <dir>/hephist.root and <dir>/uproot.root with PyROOT and compares what TH1 and
TProfile report: class, title, entries, the stored statistics (GetStats), the axes (bins, range, edges, title,
labels, alphanumeric and extendable bits), and per cell, flow cells included, the content and the error, and for a
profile the bin entries, effective entries and sums of squared weights (GetBinSumw2) and fSumw2. Numbers are equal
when they are the same double, or both NaN. It also checks that the statistics hep-hist wrote are those ROOT's own
TH1::ResetStats computes from the bins.
"""

import json
import math
import sys
from pathlib import Path


def build(d):
    import hist

    h = hist.Hist(d)
    meta = d.get("metadata", {})
    h.name = meta.get("name")
    h.label = meta.get("label")
    return h


def write_uproot(directory):
    import uproot

    catalogue = json.loads((directory / "catalogue.json").read_text())
    notes = []
    with uproot.recreate(directory / "uproot.root") as f:
        for name, d in catalogue.items():
            try:
                f[name] = build(d)
            except Exception as e:  # noqa: BLE001 - every refusal is reported
                notes.append(f"{name}: {type(e).__name__}: {e}")
    (directory / "uproot.txt").write_text("".join(n + "\n" for n in notes))
    print(f"{len(catalogue)} histograms, {len(catalogue) - len(notes)} written by uproot, {len(notes)} refused:")
    for n in notes:
        print("  " + n)


def describe(h):
    """Everything compared, as (field, value) pairs; numbers as floats."""
    import ROOT

    out = []
    dim = h.GetDimension()
    out.append(("class", h.ClassName()))
    out.append(("title", h.GetTitle()))
    out.append(("entries", h.GetEntries()))
    stats = ROOT.std.vector("double")(13)
    h.GetStats(stats.data())
    n_stats = {"TProfile": 6, "TProfile2D": 9}.get(h.ClassName(), {1: 4, 2: 7, 3: 11}[dim])
    for i in range(n_stats):
        out.append((f"stats[{i}]", stats[i]))
    for a, axis in zip("xyz", [h.GetXaxis(), h.GetYaxis(), h.GetZaxis()][:dim]):
        out.append((f"{a}.bins", axis.GetNbins()))
        out.append((f"{a}.range", (axis.GetXmin(), axis.GetXmax())))
        out.append((f"{a}.edges", tuple(axis.GetXbins()) if axis.GetXbins().GetSize() else ()))
        out.append((f"{a}.title", axis.GetTitle()))
        out.append((f"{a}.labels", tuple(axis.GetBinLabel(i) for i in range(1, axis.GetNbins() + 1)) if axis.GetLabels() else ()))
        out.append((f"{a}.alphanumeric", (bool(axis.IsAlphanumeric()), bool(axis.CanExtend()))))
    out.append(("sumw2.size", h.GetSumw2N()))
    profile = h.InheritsFrom("TProfile") or h.InheritsFrom("TProfile2D")
    for c in range(h.GetNcells()):
        out.append((f"content[{c}]", h.GetBinContent(c)))
        out.append((f"error[{c}]", h.GetBinError(c)))
        if profile:
            out.append((f"bin_entries[{c}]", h.GetBinEntries(c)))
            out.append((f"effective_entries[{c}]", h.GetBinEffectiveEntries(c)))
            out.append((f"fSumw2[{c}]", h.GetSumw2().At(c)))
    if profile:
        out.append(("bin_sumw2.size", h.GetBinSumw2().GetSize()))
        for c in range(h.GetBinSumw2().GetSize()):
            out.append((f"bin_sumw2[{c}]", h.GetBinSumw2().At(c)))
    return out


def flows(axis):
    """(bins, underflow, overflow) of a UHI axis."""
    t = axis["type"]
    if t == "regular":
        return axis["bins"], axis["underflow"], axis["overflow"]
    if t == "variable":
        return len(axis["edges"]) - 1, axis["underflow"], axis["overflow"]
    if t == "boolean":
        return 2, False, False
    return len(axis["categories"]), False, axis["flow"]


def check_against_catalogue(h, d):
    """Each ROOT cell against the UHI cell it comes from (0 where there is none, or where a histogram's flow
    cells are dropped because an axis lacks one): content, error, and a profile's entries and fSumw2."""
    import numpy as np

    axes = [flows(a) for a in d["axes"]]
    st = d["storage"]
    profile = st["type"] in ("mean", "weighted_mean")
    keep_flow = profile or all(u and o for _, u, o in axes)
    extents = [n + u + o for n, u, o in axes]
    cells = int(np.prod(extents))
    arrays = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in st.items() if k != "type"}
    if not arrays:  # an empty storage: zeros
        keys = {"int": ["values"], "double": ["values"], "weighted": ["values", "variances"], "mean": ["counts", "values", "variances"],
                "weighted_mean": ["sum_of_weights", "sum_of_weights_squared", "values", "variances"]}[st["type"]]
        arrays = {k: np.zeros(cells) for k in keys}
    problems, n = [], 0
    for c in range(h.GetNcells()):
        ix, iy, iz = ROOT_bin(h, c)
        position = 0
        for (bins, u, o), e, r in zip(axes, extents, [ix, iy, iz]):
            if r == 0:
                i = 0 if (keep_flow and u) else None
            elif r <= bins:
                i = r - 1 + u
            else:
                i = u + bins if (keep_flow and o) else None
            position = None if (position is None or i is None) else position * e + i
        def at(key):
            return 0.0 if position is None else float(arrays[key][position])
        expected = []
        if not profile:
            value = at("values")
            error = math.sqrt(at("variances")) if "variances" in arrays else math.sqrt(abs(value))
            expected = [("content", h.GetBinContent(c), value), ("error", h.GetBinError(c), error)]
        else:
            w = at("counts") if "counts" in arrays else at("sum_of_weights")
            w2 = at("sum_of_weights_squared") if "sum_of_weights_squared" in arrays else w
            mean, variance = at("values"), at("variances")
            denominator = (w - w2 / w) if (st["type"] == "weighted_mean" and w != 0) else (w - 1.0 if st["type"] == "mean" else 0.0)
            deviations = variance * denominator if (denominator > 0 and math.isfinite(denominator)) else 0.0
            expected = [("bin_entries", h.GetBinEntries(c), w), ("content", h.GetBinContent(c), mean if w != 0 else 0.0),
                        ("fSumw2", h.GetSumw2().At(c), deviations + w * mean * mean)]
            if st["type"] == "weighted_mean":
                expected.append(("bin_sumw2", h.GetBinSumw2().At(c), w2))
        for what, got, want in expected:
            n += 1
            if not (got == want or abs(got - want) <= 1e-12 * abs(want)):
                problems.append(f"{what}[{c}]: {got!r}, expected {want!r}")
    return n, problems


def ROOT_bin(h, c):
    import ROOT

    x, y, z = ROOT.std.vector("int")(1), ROOT.std.vector("int")(1), ROOT.std.vector("int")(1)
    h.GetBinXYZ(c, x.data(), y.data(), z.data())
    return x[0], y[0], z[0]


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


def compare(directory):
    import ROOT

    ours = ROOT.TFile.Open(str(directory / "hephist.root"))
    theirs = ROOT.TFile.Open(str(directory / "uproot.root"))
    names = [k.GetName() for k in ours.GetListOfKeys()]
    other = {k.GetName() for k in theirs.GetListOfKeys()}
    fields = numbers = 0
    differences = {}
    only_ours = [n for n in names if n not in other]
    for name in names:
        if name not in other:
            continue
        a, b = describe(ours.Get(name)), describe(theirs.Get(name))
        da, db = dict(a), dict(b)
        for key in dict.fromkeys([k for k, _ in a] + [k for k, _ in b]):
            fields += 1
            numbers += isinstance(da.get(key), (int, float)) and not isinstance(da.get(key), bool)
            if not same(da.get(key), db.get(key)):
                kind = key.split("[")[0]
                differences.setdefault(name, {}).setdefault(kind, []).append((key, da.get(key), db.get(key)))
    print(f"{len(names)} objects in hephist.root, {len(names) - len(only_ours)} also in uproot.root; {fields} fields compared ({numbers} numbers)")
    print("only in hephist.root (uproot refused them):", ", ".join(only_ours) or "none")
    for name, kinds in differences.items():
        for kind, items in kinds.items():
            shown = "; ".join(f"{k}: hep-hist {x!r}, uproot {y!r}" for k, x, y in items[:3])
            print(f"DIFFERENCE {name} {kind} ({len(items)}): {shown}")
    # Every object of hephist.root, those uproot refused too, against the catalogue itself, by the rules of the
    # root module.
    catalogue = json.loads((directory / "catalogue.json").read_text())
    checked = 0
    for name in names:
        n, problems = check_against_catalogue(ours.Get(name), catalogue[name])
        checked += n
        for p in problems[:3]:
            print(f"CATALOGUE {name}: {p}")
    print(f"{len(names)} objects of hephist.root: {checked} numbers compared with catalogue.json")
    # The statistics hep-hist wrote, against ROOT's own TH1::ResetStats of the same bins.
    reset = 0
    for name in names:
        h = ours.Get(name)
        stats = [x for k, x in describe(h) if k.startswith("stats[")]
        clone = h.Clone(name + "_reset")
        clone.ResetStats()
        again = [x for k, x in describe(clone) if k.startswith("stats[")]
        reset += len(stats)
        for i, (x, y) in enumerate(zip(stats, again)):
            if not (x == y or abs(x - y) <= 1e-13 * max(abs(x), abs(y))):
                print(f"RESETSTATS {name} stats[{i}]: written {x!r}, TH1::ResetStats {y!r}")
    print(f"{reset} statistics of hephist.root compared with TH1::ResetStats")


if __name__ == "__main__":
    command, directory = sys.argv[1], Path(sys.argv[2])
    {"uproot": write_uproot, "compare": compare}[command](directory)
