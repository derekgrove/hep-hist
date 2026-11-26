"""Compares the titles hep-hist writes into ROOT files with those uproot writes, for histograms hist made (not run by
cargo). With uproot and hist (2.12) in the environment:

    cargo run --features root --example uhi_to_root -- filled <dir>   # filled.root, from python/filled.json
    python tests/vectors/compare_titles.py <dir>                      # uproot writes <dir>/uproot.root, compares

Each histogram of python/filled.json is built with hist.Hist and written with uproot; for every object both files
hold, the object's title and each axis's title (fTitle) are compared. The root module documents the one expected
difference: the title of a histogram with a label (hep-hist writes the label, uproot the name). Every other title
must agree; the script exits with status 1 otherwise.
"""

import json
import sys
from pathlib import Path

import hist
import uhi.io.json
import uproot

directory = Path(sys.argv[1])
with (Path(__file__).parent / "python" / "filled.json").open() as f:
    irs = json.load(f, object_hook=uhi.io.json.object_hook)
refused = {}
with uproot.recreate(directory / "uproot.root") as out:
    for name, ir in irs.items():
        try:
            out[name] = hist.Hist(ir)
        except Exception as e:  # noqa: BLE001 - every refusal is reported
            refused[name] = f"{type(e).__name__}: {e}"
ours, theirs = uproot.open(directory / "filled.root"), uproot.open(directory / "uproot.root")
both = sorted(set(ours.keys(cycle=False)) & set(theirs.keys(cycle=False)))
compared, expected, unexpected = 0, [], []
for name in both:
    o, t = ours[name], theirs[name]
    h = hist.Hist(irs[name])
    pairs = [("title", o.member("fTitle"), t.member("fTitle"))]
    pairs += [(f"axis {k} title", o.axis(k).member("fTitle"), t.axis(k).member("fTitle")) for k in range(len(o.axes))]
    for what, x, y in pairs:
        compared += 1
        if x != y:
            documented = what == "title" and h.label and x == h.label and y == h.name
            (expected if documented else unexpected).append(f"{name} {what}: hep-hist {x!r}, uproot {y!r}")
print(f"uproot {uproot.__version__}, hist {hist.__version__}: {len(irs)} histograms, uproot wrote {len(irs) - len(refused)}, "
      f"{len(both)} in both files; {compared} titles compared, {compared - len(expected) - len(unexpected)} equal")
for x in expected:
    print("DOCUMENTED", x)
for name, why in refused.items():
    print(f"NOTE uproot refused {name}: {why[:120]}")
for x in unexpected:
    print("ERROR", x)
if unexpected:
    sys.exit(1)
print("no other differences")
