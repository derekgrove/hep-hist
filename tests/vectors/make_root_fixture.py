"""Writes root_histograms.root with PyROOT (ROOT 6.38): histograms and profiles of a few explicit fills each, so
that tests/root.rs can check the cells by hand. Synthetic contents only.

    python make_root_fixture.py <path to root_histograms.root>
"""

import sys
from array import array

import ROOT

ROOT.TH1.AddDirectory(False)
ROOT.TH1.SetDefaultSumw2(False)
out = ROOT.TFile(sys.argv[1], "RECREATE")
keep = []


def save(h):
    out.WriteObject(h, h.GetName())
    keep.append(h)


# TH1D with weights: underflow, bins 1 and 3, overflow.
h = ROOT.TH1D("th1d_sumw2", "A TH1D with weights;m [GeV];events", 4, 0.0, 4.0)
h.Sumw2()
for x, w in [(-1.0, 2.0), (0.5, 1.0), (0.5, 0.5), (2.5, 3.0), (9.0, 1.5)]:
    h.Fill(x, w)
save(h)

# TH1D without fSumw2 (weight 1 fills).
h = ROOT.TH1D("th1d_plain", "A TH1D without weights", 3, 0.0, 3.0)
for x in [-0.5, 0.5, 1.5, 1.5, 3.5]:
    h.Fill(x)
save(h)

# TH1I: an int storage.
h = ROOT.TH1I("th1i", "A TH1I", 5, 0.0, 10.0)
for x in [1.0, 1.0, 3.0, 9.0, 11.0, -2.0]:
    h.Fill(x)
save(h)

# TH1F with variable bins and weights.
h = ROOT.TH1F("th1f_var", "A variable TH1F;x;y", 4, array("d", [0.0, 1.0, 2.5, 5.0, 10.0]))
h.Sumw2()
for x, w in [(0.2, 0.25), (2.0, 2.0), (4.0, 0.5), (12.0, 1.0)]:
    h.Fill(x, w)
save(h)

# A labelled axis: two fills of ee, one of emu, then (the axis no longer extendable) the underflow and overflow
# cells set by hand.
h = ROOT.TH1D("th1d_labels", "Channels", 3, 0.0, 3.0)
for i, label in enumerate(["ee", "mumu", "emu"]):
    h.GetXaxis().SetBinLabel(i + 1, label)
for label in ["ee", "ee", "emu"]:
    h.Fill(label, 1.0)
h.SetCanExtend(ROOT.TH1.kNoAxis)
h.SetBinContent(0, 7.0)
h.SetBinContent(4, 3.0)
save(h)

# TH2D with weights, fills in every kind of flow cell.
h = ROOT.TH2D("th2d", "A TH2D;x;y", 3, 0.0, 3.0, 2, 0.0, 2.0)
h.Sumw2()
for x, y, w in [(0.5, 0.5, 1.0), (1.5, 1.5, 2.0), (2.5, -1.0, 0.5), (5.0, 0.5, 1.0), (0.5, 3.0, 4.0), (-1.0, -1.0, 1.5)]:
    h.Fill(x, y, w)
save(h)

# TH2F, variable x, without fSumw2.
h = ROOT.TH2F("th2f_var", "A variable TH2F", 2, array("d", [0.0, 1.0, 4.0]), 3, 0.0, 3.0)
for x, y in [(0.5, 0.5), (2.0, 0.5), (2.0, 2.5), (2.0, 2.5), (5.0, 1.5)]:
    h.Fill(x, y)
save(h)

# TH3D with weights.
h = ROOT.TH3D("th3d", "A TH3D", 2, 0.0, 2.0, 3, 0.0, 3.0, 2, 0.0, 2.0)
h.Sumw2()
for x, y, z, w in [(0.5, 0.5, 0.5, 1.0), (1.5, 2.5, 1.5, 2.0), (1.5, 2.5, 1.5, 0.5), (-1.0, 1.5, 0.5, 3.0), (0.5, 9.0, -1.0, 1.0)]:
    h.Fill(x, y, z, w)
save(h)

# TH3I with variable bins on every axis, without fSumw2.
edges = [array("d", e) for e in ([0.0, 1.0, 3.0], [0.0, 2.0], [0.0, 0.5, 1.0, 4.0])]
h = ROOT.TH3I("th3i_var", "A variable TH3I", 2, edges[0], 1, edges[1], 3, edges[2])
for x, y, z in [(0.5, 1.0, 0.2), (2.0, 1.0, 3.0), (2.0, 1.0, 3.0), (5.0, 1.0, 0.7), (0.5, -1.0, 0.2)]:
    h.Fill(x, y, z)
save(h)

# TProfile, unweighted: bin 1 holds 1 and 3, bin 2 holds 2, bin 3 holds 4, 4 and 7; underflow 5, overflow 6.
p = ROOT.TProfile("tprofile", "A TProfile;x;mean y", 4, 0.0, 4.0)
for x, y in [(0.5, 1.0), (0.5, 3.0), (1.5, 2.0), (2.5, 4.0), (2.5, 4.0), (2.5, 7.0), (-1.0, 5.0), (9.0, 6.0)]:
    p.Fill(x, y)
save(p)

# TProfile, weighted: fBinSumw2 is kept.
p = ROOT.TProfile("tprofile_w", "A weighted TProfile", 3, 0.0, 3.0)
for x, y, w in [(0.5, 1.0, 1.0), (0.5, 3.0, 3.0), (1.5, 2.0, 2.0), (2.5, 4.0, 0.5), (2.5, 8.0, 1.5)]:
    p.Fill(x, y, w)
save(p)

# TProfile2D, unweighted.
p = ROOT.TProfile2D("tprofile2d", "A TProfile2D", 2, 0.0, 2.0, 2, 0.0, 2.0)
for x, y, z in [(0.5, 0.5, 1.0), (0.5, 0.5, 2.0), (1.5, 0.5, 3.0), (1.5, 1.5, 4.0), (1.5, 1.5, 8.0), (3.0, 0.5, 5.0)]:
    p.Fill(x, y, z)
save(p)

out.Close()
