"""
Graphical abstract for:
  Dimension-Agnostic QCNNs with Odd-Aware Pooling:
  Resource Saturation and Parameter Efficiency in Medical Image Classification

Every number here is taken directly from the manuscript.
Output: PNG (300 dpi), PDF, TIFF, SVG  -- 4000 x 1600 px, well above the
Springer / Elsevier minimum of 1328 x 531 px.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

OUT = "."
os.makedirs(OUT, exist_ok=True)
FONT = "serif"                      # set to "Times New Roman" on Windows if preferred

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "font.family": FONT,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "stix",
})

# ---- palette -----------------------------------------------------------
CO_F, CO_L, CO_T = "#FBEFEA", "#B4441F", "#7A2E14"      # problem  (warm)
TE_F, TE_L, TE_T = "#E4F5EF", "#0F7A5F", "#075040"      # method   (teal)
PU_F, PU_L, PU_T = "#EFEEFD", "#4F45C4", "#332B86"      # results  (indigo)
GY_F, GY_L, GY_T = "#F4F2EC", "#6B6A65", "#2E2E2C"
INK, SUB, FAINT  = "#1E1E1C", "#55544F", "#9A9992"

fig = plt.figure(figsize=(13.33, 5.33))
fig.patch.set_facecolor("white")


def card(x, y, w, h, fc, ec, lw=1.5):
    fig.add_artist(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.014",
        transform=fig.transFigure, facecolor=fc, edgecolor=ec,
        linewidth=lw, zorder=0))


def inner(x, y, w, h, ec, fc="white", lw=1.3, z=1):
    fig.add_artist(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.010",
        transform=fig.transFigure, facecolor=fc, edgecolor=ec,
        linewidth=lw, zorder=z))


def t(x, y, s, size=10, color=INK, weight="normal", ha="center",
      style="normal", z=3):
    fig.text(x, y, s, fontsize=size, color=color, fontweight=weight,
             ha=ha, va="center", style=style, zorder=z)


# ================= title strip =========================================
t(0.030, 0.952, "Dimension-Agnostic QCNNs with Odd-Aware Pooling",
  size=18.5, weight="bold", ha="left")
t(0.030, 0.897,
  "Resource saturation and parameter efficiency in medical image classification",
  size=11.5, color=SUB, ha="left", style="italic")
fig.add_artist(plt.Line2D([0.030, 0.970], [0.862, 0.862], color=GY_L, lw=1.0))

CARD_Y, CARD_H = 0.118, 0.712
TOP = CARD_Y + CARD_H                                   # 0.830

# ================= CARD 1 : the constraint =============================
c1x, c1w = 0.030, 0.268
c1c = c1x + c1w / 2
card(c1x, CARD_Y, c1w, CARD_H, CO_F, CO_L)
t(c1c, 0.788, "CONVENTIONAL QCNN", size=9.5, weight="bold", color=CO_L)
t(c1c, 0.731, "Halving stalls", size=16, weight="bold", color=CO_T)
t(c1c, 0.672, "28 × 28 chest X-ray  →  d = 784  →  10 qubits", size=9.6, color=INK)

axA = fig.add_axes([c1x + 0.016, 0.512, c1w - 0.032, 0.132]); axA.axis("off")
axA.set_xlim(0, 10); axA.set_ylim(0, 2.4)
for lab, xx in [("10", 0.5), ("5", 3.9)]:
    axA.add_patch(FancyBboxPatch((xx, 0.75), 1.8, 1.1,
                  boxstyle="round,pad=0.05,rounding_size=0.24",
                  facecolor="white", edgecolor=CO_L, lw=1.7))
    axA.text(xx + 0.9, 1.30, lab, fontsize=15, fontweight="bold",
             color=CO_T, ha="center", va="center")
axA.add_patch(FancyArrowPatch((2.5, 1.30), (3.75, 1.30), arrowstyle="-|>",
              mutation_scale=13, color=CO_L, lw=1.6))
axA.add_patch(FancyArrowPatch((5.9, 1.30), (7.15, 1.30), arrowstyle="-|>",
              mutation_scale=13, color=CO_L, lw=1.6))
for dx, dy in [(1, 1), (1, -1)]:
    axA.plot([7.6 - 0.55 * dx, 7.6 + 0.55 * dx],
             [1.30 - 0.55 * dy, 1.30 + 0.55 * dy],
             color=CO_L, lw=3.6, solid_capstyle="round")
axA.text(5.0, 0.18, "5 is odd — halving is undefined",
         fontsize=9.6, color=SUB, ha="center", va="center", style="italic")

inner(c1x + 0.016, 0.288, c1w - 0.032, 0.172, CO_L)
t(c1c, 0.421, "The register size must be a power of two", size=9.9,
  weight="bold", color=CO_T)
t(c1c, 0.375, r"$\lceil \log_2 d \rceil$ — not $d$ itself", size=11.0, color=INK)
t(c1c, 0.327, "admits only  d ≤ 2, 4, 16, 256, 65 536", size=9.8, color=INK)

t(c1c, 0.233, "d = 64 is a power of two and still stalls", size=9.5,
  color=CO_T, weight="bold")
t(c1c, 0.180, "Padding wastes 23.4% of the register at d = 784;", size=9.0, color=SUB)
t(c1c, 0.148, "down-sampling changes the experiment.", size=9.0, color=SUB)

# ================= CARD 2 : the method =================================
c2x, c2w = 0.312, 0.352
c2c = c2x + c2w / 2
card(c2x, CARD_Y, c2w, CARD_H, TE_F, TE_L)
t(c2c, 0.788, "PROPOSED  ·  DA-QCNN", size=9.5, weight="bold", color=TE_L)
t(c2c, 0.731, "Odd-aware pooling (OAP)", size=16, weight="bold", color=TE_T)

# --- qubit ladder: 10 -> 5 -> 3 -> 2 -> 1, q9 carried twice ------------
axB = fig.add_axes([c2x + 0.018, 0.416, c2w - 0.036, 0.282]); axB.axis("off")
axB.set_xlim(-0.6, 10.4); axB.set_ylim(-0.9, 11.3)

LX = {0: 1.6, 1: 3.7, 2: 5.8, 3: 7.9}          # layer x positions
MX = 9.5                                        # measurement x
Y = lambda q: 9 - q                             # q0 on top

pairs = {0: [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)],
         1: [(1, 3), (5, 7)],
         2: [(3, 7)],
         3: [(7, 9)]}
drop_at = {}
for L, prs in pairs.items():
    for s_, _ in prs:
        drop_at[s_] = LX[L]
drop_at[9] = MX

# wires
for q in range(10):
    axB.plot([-0.3, drop_at[q]], [Y(q), Y(q)], color=FAINT, lw=0.9, zorder=1)
    axB.text(-0.45, Y(q), f"q{q}", fontsize=7.2, color=SUB,
             ha="right", va="center", zorder=3)

# pair units: W on the source qubit, P on the one that survives
BS = 0.56
for L, prs in pairs.items():
    for s_, k in prs:
        x = LX[L]
        axB.plot([x, x], [Y(s_), Y(k)], color=TE_L, lw=1.5, zorder=2)
        for q, lab in ((s_, "W"), (k, "P")):
            axB.add_patch(FancyBboxPatch((x - BS / 2, Y(q) - BS / 2), BS, BS,
                          boxstyle="round,pad=0.02,rounding_size=0.10",
                          facecolor="white", edgecolor=TE_L, lw=1.35, zorder=5))
            axB.text(x, Y(q), lab, fontsize=6.6, fontweight="bold",
                     color=TE_T, ha="center", va="center", zorder=6)

# q9 carried through the two odd layers at zero gate cost
for L in (1, 2):
    axB.plot(LX[L], Y(9), "o", ms=7.5, color="white",
             markeredgecolor=TE_L, markeredgewidth=1.7, zorder=5)

# measurement
axB.add_patch(FancyBboxPatch((MX - 0.34, Y(9) - 0.34), 0.68, 0.68,
              boxstyle="round,pad=0.02,rounding_size=0.10",
              facecolor=GY_F, edgecolor=GY_L, lw=1.3, zorder=5))
axB.text(MX, Y(9), "M", fontsize=7.8, fontweight="bold",
         color=GY_T, ha="center", va="center", zorder=6)

for x, lab, odd in [(LX[0], "10 → 5", False), (LX[1], "5 → 3", True),
                    (LX[2], "3 → 2", True), (LX[3], "2 → 1", False)]:
    axB.text(x, 10.85, lab, fontsize=8.2, fontweight="bold",
             color=TE_T, ha="center", va="center")
    if odd:
        axB.text(x, 10.18, "odd register", fontsize=6.6, color=CO_L,
                 ha="center", va="center", style="italic")

t(c2c, 0.392, "○  q9 carried forward through both odd layers — no gate, no ancilla",
  size=8.7, color=TE_T, style="italic")
t(c2c, 0.356, "Pair greedily in index order; carry whatever is left over.",
  size=9.5, color=INK)

# three zero-cost chips
chip_w, gap = 0.098, 0.014
x0 = c2c - (3 * chip_w + 2 * gap) / 2
for i, lab in enumerate(["+0 gates", "+0 ancillae", "+0 parameters"]):
    xi = x0 + i * (chip_w + gap)
    inner(xi, 0.276, chip_w, 0.056, TE_L)
    t(xi + chip_w / 2, 0.304, lab, size=9.6, weight="bold", color=TE_T)

inner(c2x + 0.018, 0.146, c2w - 0.036, 0.112, TE_L)
t(c2c, 0.224, "Trainable quantum encoding", size=10.2, weight="bold", color=TE_T)
t(c2c, 0.187, "scaling vector (784) + 2 encoding blocks (60),", size=9.2, color=INK)
t(c2c, 0.161, "optimised jointly with convolution and pooling", size=9.2, color=INK)

# ================= CARD 3 : results ====================================
c3x, c3w = 0.678, 0.292
c3c = c3x + c3w / 2
card(c3x, CARD_Y, c3w, CARD_H, PU_F, PU_L)
t(c3c, 0.788, "RESULTS  ·  PneumoniaMNIST", size=9.5, weight="bold", color=PU_L)
t(c3c, 0.731, "167 parameters, AUC 0.9202", size=15, weight="bold", color=PU_T)

rows = [("QCNN · discrimination", "167", "0.9202", True),
        ("CNN · matched protocol", "26,434", "0.9132", False),
        ("SVM · RBF kernel", "128,740", "0.9424", False)]
ry, rh, rgap = 0.612, 0.052, 0.012
t(c3x + 0.022, 0.690, "Model", size=8.4, color=SUB, ha="left", weight="bold")
t(c3x + 0.192, 0.690, "Params", size=8.4, color=SUB, ha="right", weight="bold")
t(c3x + 0.270, 0.690, "AUC", size=8.4, color=SUB, ha="right", weight="bold")
for i, (name, par, auc, hl) in enumerate(rows):
    y = ry - i * (rh + rgap)
    inner(c3x + 0.016, y, c3w - 0.032, rh, PU_L if hl else GY_L,
          fc="white" if hl else "#FAFAF8", lw=1.6 if hl else 1.0)
    t(c3x + 0.028, y + rh / 2, name, size=8.8,
      color=PU_T if hl else INK, weight="bold" if hl else "normal", ha="left")
    t(c3x + 0.192, y + rh / 2, par, size=9.0,
      color=PU_T if hl else INK, weight="bold" if hl else "normal", ha="right")
    t(c3x + 0.270, y + rh / 2, auc, size=9.6,
      color=PU_T if hl else INK, weight="bold" if hl else "normal", ha="right")

t(c3c, 0.455, "158× fewer parameters than the CNN", size=9.8,
  weight="bold", color=PU_T)

inner(c3x + 0.016, 0.268, c3w - 0.032, 0.152, PU_L)
t(c3c, 0.390, "Discrimination saturates at 6 qubits", size=10.2,
  weight="bold", color=PU_T)
t(c3c, 0.346, "163 parameters, within 0.0004 AUC of best", size=9.3, color=INK)
t(c3c, 0.302, "schedule 6 → 3 → 2 → 1 — needs OAP", size=9.3, color=INK)

t(c3c, 0.206, "Strongest classical baselines still lead on AUC.", size=8.8,
  color=SUB, style="italic")
t(c3c, 0.172, "All results from noiseless state-vector simulation.", size=8.8,
  color=SUB, style="italic")

# ================= chevrons between cards ==============================
for gx in (0.3045, 0.6705):
    fig.add_artist(Polygon([[gx - 0.0042, 0.496], [gx + 0.0050, 0.474],
                            [gx - 0.0042, 0.452]],
                           closed=True, transform=fig.transFigure,
                           facecolor=GY_L, edgecolor="none", zorder=6))

# ================= footer: resource accounting =========================
fig.add_artist(plt.Line2D([0.030, 0.970], [0.082, 0.082], color=GY_L, lw=0.9))
t(0.030, 0.046,
  "Full resource account  ·  10 qubits  ·  logical depth 72  ·  225 gates "
  "(65 two-qubit)  ·  no ancillae  ·  no padding  ·  no classical dimensionality reduction",
  size=9.2, color=SUB, ha="left")

for ext in ("png", "pdf", "tif", "svg"):
    fig.savefig(os.path.join(OUT, f"QCNN_Graphical_Abstract_v5.{ext}"),
                facecolor="white", bbox_inches=None)
print("written: QCNN_Graphical_Abstract_v5.{png,pdf,tif,svg}")
