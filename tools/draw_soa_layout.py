import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

N_TREES = 3
MAX_DEPTH = 4
tree_colors = ["#4C78A8", "#E45756", "#54A24B"]
tree_labels = ["Tree 0", "Tree 1", "Tree 2"]
nodes_per_depth = [2**d for d in range(MAX_DEPTH)]

TOTAL_WIDTH = 8.0
DEPTH_LABEL_W = 2.8
ARRAY_W = TOTAL_WIDTH - DEPTH_LABEL_W - 0.5

max_cells = max(n * N_TREES for n in nodes_per_depth)
cell_w_base = ARRAY_W / max_cells

CELL_H = 0.62
BRACKET_H = 0.38
ROW_H = CELL_H + BRACKET_H
GROUP_GAP = 0.40
TOTAL_ARRAYS = 2
TOTAL_H = TOTAL_ARRAYS * (MAX_DEPTH * (ROW_H + GROUP_GAP) + GROUP_GAP) + 2.0

fig, ax = plt.subplots(1, 1, figsize=(TOTAL_WIDTH, TOTAL_H))
ax.set_xlim(0, TOTAL_WIDTH)
ax.set_ylim(0, TOTAL_H)
ax.axis("off")
fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)

y_cursor = TOTAL_H - 0.3

ax.text(
    TOTAL_WIDTH / 2,
    y_cursor,
    "SoA Depth-Major Layout (3 Trees, Depth=4)",
    ha="center",
    va="top",
    fontsize=20,
    fontweight="bold",
    color="#111111",
)
y_cursor -= 0.45
ax.text(
    TOTAL_WIDTH / 2,
    y_cursor,
    "fi[depth][tree × 2^d + node_offset]  —  same depth stored contiguously",
    ha="center",
    va="top",
    fontsize=12,
    color="#666666",
    style="italic",
)
y_cursor -= 0.5

for arr_idx, arr_name in enumerate(["fi[] Feature Index", "th[] Threshold"]):
    y_cursor -= GROUP_GAP * 0.6
    ax.text(
        DEPTH_LABEL_W + ARRAY_W / 2,
        y_cursor,
        arr_name,
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#222222",
    )
    y_cursor -= 0.55

    for d in range(MAX_DEPTH):
        n_nodes = nodes_per_depth[d]
        n_cells = n_nodes * N_TREES
        cell_w = ARRAY_W / n_cells

        y_cursor -= ROW_H + GROUP_GAP * 0.4

        ax.text(
            DEPTH_LABEL_W / 2,
            y_cursor + CELL_H / 2 + BRACKET_H * 0.3,
            f"d={d}",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color="#333333",
        )
        ax.text(
            DEPTH_LABEL_W / 2,
            y_cursor + CELL_H / 2 + BRACKET_H * 0.3 - 0.32,
            f"{n_nodes}×3={n_cells}",
            ha="center",
            va="center",
            fontsize=9,
            color="#999999",
        )

        for t in range(N_TREES):
            for n in range(n_nodes):
                i = t * n_nodes + n
                x = DEPTH_LABEL_W + i * cell_w

                if arr_idx == 0:
                    if d == 0:
                        lbl = ["f3", "f7", "f0"][t]
                    elif d == 1:
                        lbl = [["f1", "f5"], ["f2", "f0"], ["f3", "f6"]][t][n]
                    elif d == 2:
                        ls = [
                            "f0",
                            "f2",
                            "f7",
                            "f4",
                            "f1",
                            "f3",
                            "f5",
                            "f6",
                            "f8",
                            "f9",
                            "f0",
                            "f2",
                        ]
                        lbl = ls[t * 4 + n]
                    else:
                        ls = [
                            "f0",
                            "f5",
                            "f2",
                            "f7",
                            "f1",
                            "f3",
                            "f6",
                            "f4",
                            "f8",
                            "f1",
                            "f4",
                            "f9",
                            "f0",
                            "f2",
                            "f5",
                            "f3",
                            "f7",
                            "f6",
                            "f8",
                            "f0",
                            "f3",
                            "f1",
                            "f9",
                            "f2",
                        ]
                        lbl = ls[t * 8 + n]
                else:
                    if d == 0:
                        lbl = [".30", ".70", ".50"][t]
                    elif d == 1:
                        lbl = [[".20", ".80"], [".10", ".60"], [".40", ".90"]][t][n]
                    elif d == 2:
                        vs = [f".{(i * 7 + 3) % 10}" for i in range(12)]
                        lbl = vs[t * 4 + n]
                    else:
                        vs = [f".{(i * 3 + 1) % 10}" for i in range(24)]
                        lbl = vs[t * 8 + n]

                rect = patches.FancyBboxPatch(
                    (x + cell_w * 0.03, y_cursor + BRACKET_H * 0.2),
                    cell_w * 0.94,
                    CELL_H * 0.88,
                    boxstyle="round,pad=0.02",
                    facecolor=tree_colors[t],
                    edgecolor="#FFFFFF",
                    linewidth=max(0.5, 1.5 - d * 0.3),
                    alpha=0.88,
                )
                ax.add_patch(rect)

                fs = max(5, min(10, int(cell_w * 11)))
                ax.text(
                    x + cell_w * 0.5,
                    y_cursor + BRACKET_H * 0.2 + CELL_H * 0.44,
                    lbl,
                    ha="center",
                    va="center",
                    fontsize=fs,
                    fontweight="bold",
                    color="white",
                    fontfamily="monospace",
                )

        bracket_y = y_cursor + BRACKET_H * 0.05
        for t in range(N_TREES):
            xs = DEPTH_LABEL_W + t * n_nodes * cell_w
            xe = xs + n_nodes * cell_w
            xm = (xs + xe) / 2
            ax.annotate(
                "",
                xy=(xe - cell_w * 0.1, bracket_y),
                xytext=(xs + cell_w * 0.1, bracket_y),
                arrowprops=dict(arrowstyle="<->", color=tree_colors[t], lw=1.3),
            )
            ax.text(
                xm,
                bracket_y - BRACKET_H * 0.25,
                tree_labels[t],
                ha="center",
                va="top",
                fontsize=8,
                color=tree_colors[t],
                fontweight="bold",
            )

    y_cursor -= GROUP_GAP * 0.3

legend_patches = [
    patches.Patch(facecolor=c, edgecolor="white", label=label, alpha=0.88)
    for c, label in zip(tree_colors, tree_labels)
]
fig.legend(
    handles=legend_patches,
    loc="lower center",
    ncol=3,
    fontsize=11,
    frameon=False,
    bbox_to_anchor=(0.5, 0.005),
)

plt.savefig(
    "images/soa_depth_major_layout.png",
    dpi=500,
    bbox_inches="tight",
    pad_inches=0.08,
    facecolor="white",
)
plt.close()
print("Saved: images/soa_depth_major_layout.png")
