import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

COLOR_INTERNAL = "#4C78A8"
COLOR_LEAF = "#54A24B"
COLOR_UNIFIED = "#E45756"
COLOR_BG = "#FAFAFA"
COLOR_BORDER = "#CCCCCC"

ASYM_DEPTH = 3
SYM_DEPTH = 3
N_LEAVES = 2**SYM_DEPTH

X_RANGE = 18.0
Y_RANGE = 8.5
X_OFF = 1.0
Y_OFF = 1.5

NODE_W = 1.8
NODE_H = 0.8
LEAF_W = 1.2
LEAF_H = 0.6

TOTAL_W = 24.0
TOTAL_H = 13.0

fig, axes = plt.subplots(1, 2, figsize=(TOTAL_W, TOTAL_H))
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.06, wspace=0.08)

for ax in axes:
    ax.set_xlim(-0.5, X_RANGE + 1.5)
    ax.set_ylim(-1.0, Y_RANGE + 2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(COLOR_BG)
    for spine in ax.spines.values():
        spine.set_visible(False)


def get_pos(d, p, max_d):
    spacing = X_RANGE / (2**d)
    x = X_OFF + p * spacing + spacing / 2
    y = Y_OFF + (max_d - d - 1) * (Y_RANGE / max_d)
    return x, y


def draw_node(ax, x, y, line1, line2, color, w=NODE_W, h=NODE_H):
    rect = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.06",
        facecolor=color,
        edgecolor="white",
        linewidth=2,
        alpha=0.92,
        zorder=3,
    )
    ax.add_patch(rect)
    if line2 is not None:
        ax.text(
            x,
            y + 0.1,
            line1,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="white",
            fontfamily="monospace",
            zorder=4,
        )
        ax.text(
            x,
            y - 0.13,
            line2,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#FFFFFFDD",
            fontfamily="monospace",
            zorder=4,
        )
    else:
        ax.text(
            x,
            y,
            line1,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white",
            fontfamily="monospace",
            zorder=4,
        )


def draw_edge(ax, x1, y1, x2, y2):
    ax.plot(
        [x1, x2], [y1 - NODE_H / 2, y2 + NODE_H / 2], color="#BBBBBB", lw=1.5, zorder=1
    )


def draw_label(ax, x, y, text, color="#E45756", fontsize=10):
    ax.text(
        x,
        y,
        text,
        fontsize=fontsize,
        color=color,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=5,
        bbox=dict(
            boxstyle="round,pad=0.15", facecolor="white", edgecolor=color, alpha=0.85
        ),
    )


asym_nodes = {
    (0, 0): ("f0", "\u22640.50", "int"),
    (1, 0): ("f3", "\u22640.30", "int"),
    (1, 1): ("f1", "\u22640.70", "int"),
    (2, 0): ("f2", "\u22640.40", "int"),
    (2, 1): ("1.20", None, "leaf"),
    (2, 2): ("f5", "\u22640.60", "int"),
    (2, 3): ("0.80", None, "leaf"),
}
asym_children = {
    (0, 0): [(1, 0), (1, 1)],
    (1, 0): [(2, 0), (2, 1)],
    (1, 1): [(2, 2), (2, 3)],
}

asym_leaves = {
    (3, 0): "0.50",
    (3, 1): "2.10",
    (3, 4): "1.50",
    (3, 5): "0.30",
}
asym_leaf_parents = {
    (2, 0): [(3, 0), (3, 1)],
    (2, 2): [(3, 4), (3, 5)],
}

splits = [
    ("f0", "\u22640.50"),
    ("f3", "\u22640.30"),
    ("f1", "\u22640.70"),
]
OBL_DEPTH = len(splits)

sym_leaf_vals = [0.5, 2.1, 1.2, 1.2, 1.5, 0.3, 0.8, 0.8]

ax_left = axes[0]

ax_left.add_patch(
    patches.FancyBboxPatch(
        (-0.3, -0.6),
        X_RANGE + 2.0,
        Y_RANGE + 3.0,
        boxstyle="round,pad=0.15",
        facecolor="white",
        edgecolor=COLOR_BORDER,
        linewidth=1.5,
        zorder=0,
    )
)

ax_left.text(
    X_RANGE / 2 + 0.5,
    Y_RANGE + 2.0,
    "Asymmetric Tree (Original)",
    ha="center",
    fontsize=18,
    fontweight="bold",
    color="#222222",
    zorder=5,
)
ax_left.text(
    X_RANGE / 2 + 0.5,
    Y_RANGE + 1.4,
    "Same depth \u2192 different features & thresholds",
    ha="center",
    fontsize=12,
    color=COLOR_UNIFIED,
    fontweight="bold",
    zorder=5,
)

drawn = set()
for d in range(ASYM_DEPTH):
    for p in range(2**d):
        key = (d, p)
        if key not in asym_nodes:
            continue
        info = asym_nodes[key]
        x, y = get_pos(d, p, ASYM_DEPTH + 1)
        if info[2] == "int":
            draw_node(ax_left, x, y, info[0], info[1], COLOR_INTERNAL)
        else:
            draw_node(ax_left, x, y, info[0], None, COLOR_LEAF, w=LEAF_W, h=LEAF_H)
        drawn.add(key)

leaf_spacing = X_RANGE / (2**ASYM_DEPTH)
for (d_leaf, p_leaf), val in asym_leaves.items():
    x = X_OFF + p_leaf * leaf_spacing + leaf_spacing / 2
    y = Y_OFF + (ASYM_DEPTH - d_leaf) * (Y_RANGE / (ASYM_DEPTH + 1)) + 0.0
    draw_node(ax_left, x, y, val, None, COLOR_LEAF, w=LEAF_W, h=LEAF_H)
    drawn.add((d_leaf, p_leaf))

for parent, children in asym_children.items():
    if parent not in drawn:
        continue
    px, py = get_pos(parent[0], parent[1], ASYM_DEPTH + 1)
    for cd, cp in children:
        if (cd, cp) not in drawn:
            continue
        cx, cy = get_pos(cd, cp, ASYM_DEPTH + 1)
        draw_edge(ax_left, px, py, cx, cy)

for parent, children in asym_leaf_parents.items():
    px, py = get_pos(parent[0], parent[1], ASYM_DEPTH + 1)
    for cd, cp in children:
        x = X_OFF + cp * leaf_spacing + leaf_spacing / 2
        y = Y_OFF + (ASYM_DEPTH - cd) * (Y_RANGE / (ASYM_DEPTH + 1))
        draw_edge(ax_left, px, py, x, y)

x1, y1 = get_pos(1, 0, ASYM_DEPTH + 1)
x2, y2 = get_pos(1, 1, ASYM_DEPTH + 1)
draw_label(
    ax_left,
    (x1 + x2) / 2 + 1.0,
    (y1 + y2) / 2 + 0.8,
    "depth=1:\nf3 \u2260 f1\nDifferent features!",
)

ax_right = axes[1]

ax_right.add_patch(
    patches.FancyBboxPatch(
        (-0.3, -0.6),
        X_RANGE + 2.0,
        Y_RANGE + 3.0,
        boxstyle="round,pad=0.15",
        facecolor="white",
        edgecolor=COLOR_BORDER,
        linewidth=1.5,
        zorder=0,
    )
)

ax_right.text(
    X_RANGE / 2 + 0.5,
    Y_RANGE + 2.0,
    "Symmetric Tree (Oblivious)",
    ha="center",
    fontsize=18,
    fontweight="bold",
    color="#222222",
    zorder=5,
)
ax_right.text(
    X_RANGE / 2 + 0.5,
    Y_RANGE + 1.4,
    "Same depth \u2192 identical feature & threshold \u2192 bitmask \u2192 LUT",
    ha="center",
    fontsize=12,
    color=COLOR_UNIFIED,
    fontweight="bold",
    zorder=5,
)

MAX_D_SYM = OBL_DEPTH + 1
for d in range(OBL_DEPTH):
    feat, th = splits[d]
    for p in range(2**d):
        x, y = get_pos(d, p, MAX_D_SYM)
        draw_node(ax_right, x, y, feat, th, COLOR_UNIFIED)

    level_y = get_pos(d, 0, MAX_D_SYM)[1]
    ax_right.text(
        X_RANGE + 1.2,
        level_y + 0.15,
        f"Level {d}:",
        ha="left",
        fontsize=10,
        color="#666666",
        fontweight="bold",
        va="center",
        zorder=5,
    )
    ax_right.text(
        X_RANGE + 1.2,
        level_y - 0.2,
        f"ALL {feat}{th}",
        ha="left",
        fontsize=9,
        color=COLOR_UNIFIED,
        fontweight="bold",
        va="center",
        zorder=5,
    )

n_leaves = 2**OBL_DEPTH
leaf_sp = X_RANGE / n_leaves
leaf_w_actual = min(LEAF_W, leaf_sp * 0.85)
leaf_y = get_pos(OBL_DEPTH - 1, 0, MAX_D_SYM)[1] - Y_RANGE / MAX_D_SYM

for i in range(n_leaves):
    x = X_OFF + i * leaf_sp + leaf_sp / 2
    val = sym_leaf_vals[i]
    rect = patches.FancyBboxPatch(
        (x - leaf_w_actual / 2, leaf_y - LEAF_H / 2),
        leaf_w_actual,
        LEAF_H,
        boxstyle="round,pad=0.03",
        facecolor=COLOR_LEAF,
        edgecolor="white",
        linewidth=1.5,
        alpha=0.92,
        zorder=3,
    )
    ax_right.add_patch(rect)
    fs = max(6, min(10, int(leaf_w_actual * 9)))
    ax_right.text(
        x,
        leaf_y,
        f"{val:.1f}",
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color="white",
        fontfamily="monospace",
        zorder=4,
    )

for d in range(OBL_DEPTH):
    for p in range(2**d):
        px, py = get_pos(d, p, MAX_D_SYM)
        for c_off in [0, 1]:
            cp = 2 * p + c_off
            if d + 1 < OBL_DEPTH:
                cx, cy = get_pos(d + 1, cp, MAX_D_SYM)
            else:
                cx = X_OFF + cp * leaf_sp + leaf_sp / 2
                cy = leaf_y + LEAF_H / 2
            draw_edge(ax_right, px, py, cx, cy)

ax_right.text(
    X_RANGE / 2 + 0.5,
    leaf_y - 1.0,
    f"LUT[{n_leaves}] = {n_leaves} leaf values (2^{OBL_DEPTH})",
    ha="center",
    fontsize=13,
    color="#666666",
    fontweight="bold",
    zorder=5,
)

arrow_x = X_RANGE + 0.5
arrow_y = Y_RANGE / 2 + 1.5
fig.text(
    0.5,
    0.94,
    "Asymmetric \u2192 Symmetric (Oblivious) Tree Conversion",
    ha="center",
    fontsize=22,
    fontweight="bold",
    color="#111111",
    transform=fig.transFigure,
)
fig.text(
    0.5,
    0.912,
    "Same depth, same split condition \u2192 bitmask index \u2192 LUT lookup (branchless)",
    ha="center",
    fontsize=13,
    color="#666666",
    style="italic",
    transform=fig.transFigure,
)

legend_items = [
    (COLOR_INTERNAL, "Internal node (varying feature per node)"),
    (COLOR_UNIFIED, "Oblivious node (same feature per level)"),
    (COLOR_LEAF, "Leaf node (prediction value)"),
]
for i, (color, text) in enumerate(legend_items):
    fig.patches.append(
        patches.FancyBboxPatch(
            (0.06, 0.055 - i * 0.025),
            0.012,
            0.015,
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="white",
            boxstyle="round,pad=0.002",
            alpha=0.92,
        )
    )
    fig.text(
        0.08,
        0.062 - i * 0.025,
        text,
        fontsize=11,
        color="#444444",
        transform=fig.transFigure,
        va="center",
    )

plt.savefig(
    "images/asymmetric_to_symmetric.png",
    dpi=500,
    bbox_inches="tight",
    pad_inches=0.1,
    facecolor="white",
)
plt.close()
print("Saved: images/asymmetric_to_symmetric.png")
