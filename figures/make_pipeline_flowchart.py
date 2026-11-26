import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch, Circle, Ellipse

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300,
    "font.family": "serif", "mathtext.fontset": "cm",
})

# palette matched to the reference figure
TEAL   = "#B2E0DC"
BLUE   = "#CBD5F0"
PURPLE = "#D8CCEC"
GREEN  = "#BFE3CE"
GREY   = "#D9D9D9"
CREAM  = "#EDE7DA"
EDGE   = "#000000"
TITLE  = "#7A2E14"

fig, ax = plt.subplots(figsize=(10.6, 9.0))
ax.set_xlim(-2, 102); ax.set_ylim(-2, 100); ax.axis("off")
fig.patch.set_facecolor("white")

# ---------------- title ----------------
ax.text(50, 98.0, "Figure 1", ha="center", va="center",
        fontsize=13, fontweight="bold", color="black")
ax.text(50, 95.0, "Dimension-agnostic QCNN: encoding, pooling and readout pipeline",
        ha="center", va="center", fontsize=12, fontweight="bold", color=TITLE)

def box(x, y, w, h, lines, fc, fs=8.0, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle="round,pad=0.30,rounding_size=0.8",
        facecolor=fc, edgecolor=EDGE, linewidth=lw, zorder=3))
    n = len(lines)
    for i, (t, size, weight) in enumerate(lines):
        yy = y + h - (h / (n + 1)) * (i + 1)
        ax.text(x + w/2, yy, t, ha="center", va="center",
                fontsize=size, fontweight=weight, zorder=4)

def arr(p0, p1, rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
        lw=lw, color="black", zorder=2,
        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

# ================= ICONS =================
def icon_imagestack(cx, cy):
    for k, off in enumerate([(-1.6, -1.6), (-0.8, -0.8), (0, 0)]):
        ax.add_patch(Rectangle((cx-4.2+off[0], cy-3.4+off[1]), 8.4, 6.8,
            facecolor="#3A3A3A" if k < 2 else "#555555",
            edgecolor="black", lw=0.6, zorder=3+k))
    rng = np.random.default_rng(3)
    for _ in range(70):
        ax.add_patch(Circle((cx-4.2+rng.random()*8.4, cy-3.4+rng.random()*6.8),
                            0.13, color="#C8C8C8", zorder=6))
    ax.add_patch(Ellipse((cx+0.4, cy+0.2), 4.6, 3.4, angle=-20,
        facecolor="none", edgecolor="#D8D8D8", lw=0.8, zorder=7))

def icon_grid(cx, cy):
    s, n = 7.6, 6
    ax.add_patch(Rectangle((cx-s/2, cy-s/2), s, s,
        facecolor="white", edgecolor="black", lw=1.0, zorder=3))
    for i in range(1, n):
        ax.plot([cx-s/2+i*s/n]*2, [cy-s/2, cy+s/2], color="black", lw=0.5, zorder=4)
        ax.plot([cx-s/2, cx+s/2], [cy-s/2+i*s/n]*2, color="black", lw=0.5, zorder=4)

def icon_amplitudes(cx, cy):
    ax.add_patch(Rectangle((cx-4.6, cy-3.6), 9.2, 7.2,
        facecolor="white", edgecolor="black", lw=1.0, zorder=3))
    rng = np.random.default_rng(7)
    xs = np.linspace(cx-3.9, cx+3.9, 14)
    hs = np.abs(rng.normal(0, 1, 14)); hs = 0.6 + 4.4*hs/hs.max()
    for x, h in zip(xs, hs):
        ax.plot([x, x], [cy-2.9, cy-2.9+h], color="black", lw=1.1, zorder=4)
    ax.plot([cx-4.1, cx+4.1], [cy-2.9]*2, color="black", lw=0.7, zorder=4)

def icon_circuit(cx, cy):
    ax.add_patch(Rectangle((cx-4.8, cy-3.6), 9.6, 7.2,
        facecolor="white", edgecolor="black", lw=1.0, zorder=3))
    for i, yy in enumerate([cy+2.1, cy+0.7, cy-0.7, cy-2.1]):
        ax.plot([cx-4.1, cx+4.1], [yy, yy], color="black", lw=0.55, zorder=4)
        ax.add_patch(Rectangle((cx-2.4, yy-0.55), 1.5, 1.1,
            facecolor="white", edgecolor="black", lw=0.7, zorder=5))
        ax.text(cx-1.65, yy, "$U$", ha="center", va="center", fontsize=4.4, zorder=6)
    ax.plot([cx+1.6, cx+1.6], [cy-2.1, cy+2.1], color="black", lw=0.8, zorder=5)
    for yy in [cy+2.1, cy+0.7, cy-0.7, cy-2.1]:
        ax.add_patch(Circle((cx+1.6, yy), 0.30, color="black", zorder=6))

def icon_register(cx, cy):
    groups = [(10, cx-12.0), (5, cx-5.0), (3, cx+0.6), (2, cx+5.4), (1, cx+9.6)]
    for cnt, gx in groups:
        top = cy + 0.5*(cnt-1)*0.95
        for j in range(cnt):
            ax.add_patch(Circle((gx, top - j*0.95), 0.34,
                facecolor="#0F6E56", edgecolor="black", lw=0.3, zorder=4))
        ax.text(gx, cy - 4.0, str(cnt), ha="center", va="center",
                fontsize=6.2, zorder=4)
    for a, b in zip(groups[:-1], groups[1:]):
        ax.annotate("", xy=(b[1]-1.3, cy), xytext=(a[1]+1.3, cy),
                    arrowprops=dict(arrowstyle="->", lw=0.8, color="black"), zorder=4)

def icon_stack_db(cx, cy):
    for i, yy in enumerate([cy-3.0, cy-1.0, cy+1.0]):
        ax.add_patch(Rectangle((cx-4.2, yy), 8.4, 1.9, facecolor="#1F1F1F",
                               edgecolor="none", zorder=3+i))
        ax.add_patch(Ellipse((cx, yy+1.9), 8.4, 2.3, facecolor="#2E2E2E",
                             edgecolor="#111111", lw=0.5, zorder=4+i))
        ax.add_patch(Ellipse((cx, yy), 8.4, 2.3, facecolor="#1F1F1F",
                             edgecolor="#111111", lw=0.5, zorder=3+i))

# ================= ROW 1 =================
r1y, r1h = 74.0, 8.6
xs1 = [3.0, 27.0, 51.0, 75.0]; w1 = 22.0

icon_imagestack(xs1[0]+w1/2, 89.0)
box(xs1[0], r1y, w1, r1h, [
    ("MedMNIST image", 8.6, "bold"),
    (r"$X \in \mathbb{R}^{28\times 28}$", 8.0, "normal"),
    (r"$d = 784$ features", 7.6, "normal")], TEAL)

icon_grid(xs1[1]+w1/2, 89.0)
box(xs1[1], r1y, w1, r1h, [
    ("Flatten & scale", 8.6, "bold"),
    (r"$\tilde{x} = s \odot x$", 8.0, "normal"),
    (r"$784$ trainable weights", 7.6, "normal")], TEAL)

icon_amplitudes(xs1[2]+w1/2, 89.0)
box(xs1[2], r1y, w1, r1h, [
    ("Amplitude encoding", 8.6, "bold"),
    (r"$|\psi\rangle = \sum_j \tilde{x}_j |j\rangle$", 8.0, "normal"),
    (r"$n = \lceil \log_2 d \rceil = 10$", 7.6, "normal")], TEAL)

icon_circuit(xs1[3]+w1/2, 89.0)
box(xs1[3], r1y, w1, r1h, [
    ("Encoding blocks", 8.6, "bold"),
    (r"$V_\ell(\Theta_{\mathrm{enc}}),\; L = 2$", 8.0, "normal"),
    (r"$R_zR_yR_z$ + CZ ring", 7.6, "normal")], TEAL)

for a, b in zip(xs1[:-1], xs1[1:]):
    arr((a+w1, r1y+r1h/2), (b, r1y+r1h/2))

# elbow from row 1 into row 2
ax.plot([xs1[3]+w1/2, xs1[3]+w1/2], [r1y, 67.5], color="black", lw=1.0, zorder=2)
ax.plot([xs1[3]+w1/2, 61.0], [67.5, 67.5], color="black", lw=1.0, zorder=2)
arr((61.0, 67.5), (61.0, 63.0))

# ================= ROW 2 =================
r2y, r2h = 52.5, 10.0
icon_register(24.0, 69.0)
box(6.0, r2y, 40.0, r2h, [
    ("Odd-aware pooling schedule", 8.6, "bold"),
    (r"$10 \rightarrow 5 \rightarrow 3 \rightarrow 2 \rightarrow 1$", 8.4, "normal"),
    ("unpaired qubit carried: 0 gates, 0 ancillae", 7.4, "normal")], GREEN)

box(51.0, r2y, 40.0, r2h, [
    ("Convolution and pooling", 8.6, "bold"),
    (r"$W(\theta_{\mathrm{conv}}),\; P(\theta_{\mathrm{pool}})$", 8.2, "normal"),
    ("9 + 2 parameters per pair, 9 pairs", 7.4, "normal")], GREEN)

arr((51.0, r2y+r2h/2), (46.0, r2y+r2h/2))
ax.plot([26.0, 26.0], [r2y, 47.5], color="black", lw=1.0, zorder=2)
ax.plot([26.0, 40.0], [47.5, 47.5], color="black", lw=1.0, zorder=2)
arr((40.0, 47.5), (40.0, 43.5))

# ================= ROW 3 =================
icon_stack_db(18.0, 36.5)
box(31.0, 32.0, 40.0, 11.0, [
    ("Pauli readout", 8.6, "bold"),
    (r"$f = [\,\langle Z_q\rangle, \langle X_q\rangle, \langle Y_q\rangle\,]$", 8.2, "normal"),
    (r"$\hat{y} = \mathrm{softmax}(W^{\mathsf{T}}f + b)$", 8.0, "normal")], GREY)

# fan out to the three configurations
ax.plot([51.0, 51.0], [32.0, 28.0], color="black", lw=1.0, zorder=2)
ax.plot([15.0, 86.0], [28.0, 28.0], color="black", lw=1.0, zorder=2)
for cx in [15.0, 51.0, 86.0]:
    arr((cx, 28.0), (cx, 24.0))

# ================= ROW 4 =================
r4y, r4h = 14.0, 10.0
box(2.0, r4y, 26.0, r4h, [
    ("Frozen encoding", 8.4, "bold"),
    ("107 parameters", 8.0, "normal"),
    ("AUC 0.9149", 8.0, "normal")], BLUE)
box(38.0, r4y, 26.0, r4h, [
    ("Discrimination mode", 8.4, "bold"),
    ("167 parameters", 8.0, "normal"),
    ("AUC 0.9202", 8.0, "bold")], TEAL)
box(73.0, r4y, 26.0, r4h, [
    ("Calibration mode", 8.4, "bold"),
    ("951 parameters", 8.0, "normal"),
    ("macro F1 0.7965", 8.0, "normal")], PURPLE)

for cx in [15.0, 51.0, 86.0]:
    ax.plot([cx, cx], [r4y, 10.0], color="black", lw=1.0, zorder=2)
ax.plot([15.0, 86.0], [10.0, 10.0], color="black", lw=1.0, zorder=2)
arr((51.0, 10.0), (51.0, 7.6))

# ================= ROW 5 =================
ax.text(28.0, 3.4, r"$\Sigma$", ha="center", va="center", fontsize=26, zorder=4)
box(36.0, 0.4, 44.0, 7.2, [
    ("Six qubits suffice: saturation at $d = 64$", 8.4, "bold"),
    (r"163 parameters, within $0.0004$ of best AUC", 7.8, "normal")], GREEN)

fig.savefig("qcnn_flow.png", dpi=300, facecolor="white", bbox_inches="tight")
fig.savefig("qcnn_flow.pdf", facecolor="white", bbox_inches="tight")
print("written")
