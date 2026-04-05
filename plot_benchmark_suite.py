#!/usr/bin/env python3
"""
Reads benchmark_results.json and generates publication-quality figures
comparing mask interpolation methods across quality metrics and latency.
"""

import json
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from collections import defaultdict

# --- Config ---
RESULTS_PATH = os.path.expanduser(
    "~/Documents/sinkhorn-swift/benchmark_suite_results/benchmark_results.json"
)
OUTPUT_DIR = os.path.expanduser(
    "~/Documents/sinkhorn-swift/benchmark_suite_results"
)

METHOD_COLORS = {
    "mask-hold":       "#999999",
    "mask-blend":      "#377eb8",
    "bbox-interp":     "#ff7f00",
    "sinkhorn-256":    "#e41a1c",
    "sinkhorn-512":    "#984ea3",
    "flow-apple-low":  "#66c2a5",
    "flow-apple-med":  "#4daf4a",
    "flow-apple-high": "#1b7837",
    "flow-bidir-med":  "#a65628",
    "flow-occ-med":    "#d95f02",
    "flow-lk-metal":   "#f781bf",
}

METHOD_MARKERS = {
    "mask-hold":       "x",
    "mask-blend":      "s",
    "bbox-interp":     "D",
    "sinkhorn-256":    "^",
    "sinkhorn-512":    "o",
    "flow-apple-low":  "v",
    "flow-apple-med":  "v",
    "flow-apple-high": "v",
    "flow-bidir-med":  "<",
    "flow-occ-med":    "P",
    "flow-lk-metal":   ">",
}

METHOD_LABELS = {
    "mask-hold":       "Mask Hold",
    "mask-blend":      "Mask Blend",
    "bbox-interp":     "BBox Interp",
    "sinkhorn-256":    "Sinkhorn-256",
    "sinkhorn-512":    "Sinkhorn-512",
    "flow-apple-low":  "Apple Flow (low)",
    "flow-apple-med":  "Apple Flow (med)",
    "flow-apple-high": "Apple Flow (high)",
    "flow-bidir-med":  "Bidir Flow (med)",
    "flow-occ-med":    "Occ-Aware Flow",
    "flow-lk-metal":   "Lucas-Kanade",
}


def load_results(path):
    with open(path, "r") as f:
        return json.load(f)


def get_color(method):
    return METHOD_COLORS.get(method, "#333333")


def get_marker(method):
    return METHOD_MARKERS.get(method, "o")


def get_label(method):
    return METHOD_LABELS.get(method, method)


def fig_quality_vs_stride(data, output_dir):
    """
    Figure 1: Quality metrics (IoU, Dice, Boundary F, Contour RMSE) vs keyframe stride.
    One subplot per metric, lines for each method.
    """
    global_summaries = data["perMethodGlobal"]

    # Group by method
    by_method = defaultdict(list)
    for s in global_summaries:
        by_method[s["method"]].append(s)

    # Sort each method's entries by stride
    for m in by_method:
        by_method[m].sort(key=lambda x: x["stride"])

    metrics = [
        ("iouMean",         "Mean IoU (Jaccard)",     (0, 1)),
        ("diceMean",        "Mean Dice",              (0, 1)),
        ("boundaryFMean",   "Mean Boundary F@2px",    (0, 1)),
        ("contourRMSEMean", "Mean Contour RMSE (px)", None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (key, title, ylim) in zip(axes, metrics):
        for method, entries in sorted(by_method.items()):
            strides_list = [e["stride"] for e in entries]
            values = [e[key] for e in entries]
            ax.plot(strides_list, values,
                    marker=get_marker(method), color=get_color(method),
                    label=get_label(method), linewidth=2, markersize=7)
        ax.set_xlabel("Keyframe Stride", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="best")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Interpolation Quality vs Keyframe Stride", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(output_dir, "quality_vs_stride.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_latency_breakdown(data, output_dir):
    """
    Figure 2: Stacked bar chart of prepare + interpolate latency per method (at stride=4).
    """
    global_summaries = data["perMethodGlobal"]
    stride_target = 4

    entries = [s for s in global_summaries if s["stride"] == stride_target]
    if not entries:
        # Fallback to whatever stride is available
        all_strides = sorted(set(s["stride"] for s in global_summaries))
        stride_target = all_strides[len(all_strides) // 2]
        entries = [s for s in global_summaries if s["stride"] == stride_target]

    entries.sort(key=lambda x: x["avgPrepareMs"] + x["avgInterpolateMs"])

    methods = [get_label(e["method"]) for e in entries]
    prepare = [e["avgPrepareMs"] for e in entries]
    interp = [e["avgInterpolateMs"] for e in entries]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(methods))
    bar_width = 0.5

    colors_prep = [get_color(e["method"]) for e in entries]
    ax.barh(x, prepare, bar_width, label="Prepare (per pair)", color=colors_prep, alpha=0.8)
    ax.barh(x, interp, bar_width, left=prepare, label="Interpolate (per frame)",
            color=colors_prep, alpha=0.4, hatch="//")

    ax.set_yticks(x)
    ax.set_yticklabels(methods, fontsize=10)
    ax.set_xlabel("Latency (ms)", fontsize=11)
    ax.set_title(f"Latency Breakdown (stride={stride_target})", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)

    # Add total ms labels
    for i, e in enumerate(entries):
        total = e["avgPrepareMs"] + e["avgInterpolateMs"]
        ax.text(total + 0.1, i, f"{total:.2f} ms", va="center", fontsize=9)

    fig.tight_layout()
    path = os.path.join(output_dir, "latency_breakdown.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_pareto(data, output_dir):
    """
    Figure 3: Pareto plot — Mean IoU vs Amortized FPS for each method at each stride.
    """
    global_summaries = data["perMethodGlobal"]

    fig, ax = plt.subplots(figsize=(10, 7))

    # Group by method for connecting lines
    by_method = defaultdict(list)
    for s in global_summaries:
        by_method[s["method"]].append(s)

    for method, entries in sorted(by_method.items()):
        entries.sort(key=lambda x: x["stride"])
        fps_list = [e["amortizedFPS"] for e in entries]
        iou_list = [e["iouMean"] for e in entries]
        strides_list = [e["stride"] for e in entries]

        ax.plot(fps_list, iou_list,
                marker=get_marker(method), color=get_color(method),
                label=get_label(method), linewidth=2, markersize=9)

        # Annotate stride on each point
        for fps, iou, s in zip(fps_list, iou_list, strides_list):
            ax.annotate(f"s={s}", (fps, iou), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, color=get_color(method))

    ax.set_xlabel("Amortized FPS", fontsize=12)
    ax.set_ylabel("Mean IoU", fontsize=12)
    ax.set_title("Quality vs Speed Pareto", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "pareto_iou_vs_fps.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_per_sequence(data, output_dir):
    """
    Figure 4: Per-sequence IoU comparison heatmap at stride=4.
    Rows = sequences, Columns = methods.
    """
    seq_summaries = data["perMethodSequence"]

    # Pick a representative stride
    all_strides = sorted(set(s["stride"] for s in seq_summaries))
    stride_target = 4 if 4 in all_strides else all_strides[len(all_strides) // 2]

    filtered = [s for s in seq_summaries if s["stride"] == stride_target]
    if not filtered:
        print("  Skipping per-sequence heatmap (no data)")
        return

    methods = sorted(set(s["method"] for s in filtered))
    sequences = sorted(set(s["sequence"] for s in filtered))

    # Build matrix
    matrix = np.full((len(sequences), len(methods)), np.nan)
    for s in filtered:
        r = sequences.index(s["sequence"])
        c = methods.index(s["method"])
        matrix[r, c] = s["iouMean"]

    fig, ax = plt.subplots(figsize=(max(8, len(methods) * 1.8), max(4, len(sequences) * 0.8)))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0.3, vmax=1.0)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([get_label(m) for m in methods], rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(sequences)))
    ax.set_yticklabels(sequences, fontsize=10)

    # Annotate cells
    for r in range(len(sequences)):
        for c in range(len(methods)):
            val = matrix[r, c]
            if not np.isnan(val):
                color = "white" if val < 0.5 else "black"
                ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=9, color=color)

    fig.colorbar(im, ax=ax, label="Mean IoU", shrink=0.8)
    ax.set_title(f"Mean IoU per Sequence (stride={stride_target})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(output_dir, "per_sequence_heatmap.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_iou_distributions(data, output_dir):
    """
    Figure 5: Box plots of IoU distributions per method at stride=4.
    """
    per_frame = data["perFrame"]
    all_strides = sorted(set(f["stride"] for f in per_frame))
    stride_target = 4 if 4 in all_strides else all_strides[len(all_strides) // 2]

    filtered = [f for f in per_frame if f["stride"] == stride_target]
    if not filtered:
        return

    by_method = defaultdict(list)
    for f in filtered:
        by_method[f["method"]].append(f["iou"])

    methods_sorted = sorted(by_method.keys(), key=lambda m: np.median(by_method[m]), reverse=True)

    fig, ax = plt.subplots(figsize=(max(8, len(methods_sorted) * 1.5), 6))
    box_data = [by_method[m] for m in methods_sorted]
    bp = ax.boxplot(box_data, patch_artist=True, showmeans=True,
                    meanprops=dict(marker="D", markerfacecolor="red", markersize=5))

    for i, m in enumerate(methods_sorted):
        bp["boxes"][i].set_facecolor(get_color(m))
        bp["boxes"][i].set_alpha(0.6)

    ax.set_xticklabels([get_label(m) for m in methods_sorted], rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("IoU", fontsize=11)
    ax.set_title(f"IoU Distribution per Method (stride={stride_target})", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    path = os.path.join(output_dir, "iou_distributions.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def fig_combined_summary(data, output_dir):
    """
    Figure 6 (main figure): 2x2 layout combining the most important views:
    - Top-left:  IoU vs stride
    - Top-right: Pareto (IoU vs FPS)
    - Bottom-left:  Dice vs stride
    - Bottom-right: IoU box plots at stride=4
    """
    global_summaries = data["perMethodGlobal"]
    per_frame = data["perFrame"]

    by_method = defaultdict(list)
    for s in global_summaries:
        by_method[s["method"]].append(s)
    for m in by_method:
        by_method[m].sort(key=lambda x: x["stride"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Top-left: IoU vs stride
    ax = axes[0, 0]
    for method, entries in sorted(by_method.items()):
        strs = [e["stride"] for e in entries]
        ious = [e["iouMean"] for e in entries]
        ax.plot(strs, ious, marker=get_marker(method), color=get_color(method),
                label=get_label(method), linewidth=2.5, markersize=8)
        # Add IQR band
        p25 = [e["iouP25"] for e in entries]
        p75 = [e["iouP75"] for e in entries]
        ax.fill_between(strs, p25, p75, color=get_color(method), alpha=0.1)
    ax.set_xlabel("Keyframe Stride", fontsize=11)
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.set_title("IoU vs Keyframe Stride", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Top-right: Pareto
    ax = axes[0, 1]
    for method, entries in sorted(by_method.items()):
        fps_list = [e["amortizedFPS"] for e in entries]
        iou_list = [e["iouMean"] for e in entries]
        ax.plot(fps_list, iou_list, marker=get_marker(method), color=get_color(method),
                label=get_label(method), linewidth=2.5, markersize=9)
        for fps, iou, e in zip(fps_list, iou_list, entries):
            ax.annotate(f"s={e['stride']}", (fps, iou), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color=get_color(method))
    ax.set_xlabel("Amortized FPS", fontsize=11)
    ax.set_ylabel("Mean IoU", fontsize=11)
    ax.set_title("Quality vs Speed Pareto", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Bottom-left: Dice vs stride
    ax = axes[1, 0]
    for method, entries in sorted(by_method.items()):
        strs = [e["stride"] for e in entries]
        dices = [e["diceMean"] for e in entries]
        ax.plot(strs, dices, marker=get_marker(method), color=get_color(method),
                label=get_label(method), linewidth=2.5, markersize=8)
    ax.set_xlabel("Keyframe Stride", fontsize=11)
    ax.set_ylabel("Mean Dice", fontsize=11)
    ax.set_title("Dice vs Keyframe Stride", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Bottom-right: IoU box plots at stride=4
    ax = axes[1, 1]
    all_strides = sorted(set(f["stride"] for f in per_frame))
    stride_target = 4 if 4 in all_strides else all_strides[len(all_strides) // 2]
    filtered = [f for f in per_frame if f["stride"] == stride_target]
    by_method_frame = defaultdict(list)
    for f in filtered:
        by_method_frame[f["method"]].append(f["iou"])

    methods_sorted = sorted(by_method_frame.keys(),
                            key=lambda m: np.median(by_method_frame[m]), reverse=True)
    box_data = [by_method_frame[m] for m in methods_sorted]
    if box_data:
        bp = ax.boxplot(box_data, patch_artist=True, showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="red", markersize=5))
        for i, m in enumerate(methods_sorted):
            bp["boxes"][i].set_facecolor(get_color(m))
            bp["boxes"][i].set_alpha(0.6)
        ax.set_xticklabels([get_label(m) for m in methods_sorted], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("IoU", fontsize=11)
    ax.set_title(f"IoU Distribution (stride={stride_target})", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    fig.suptitle("Mask Interpolation Benchmark", fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(output_dir, "benchmark_summary.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"  Saved {path}")
    plt.close(fig)


def main():
    results_path = sys.argv[1] if len(sys.argv) > 1 else RESULTS_PATH
    output_dir = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_DIR

    if not os.path.exists(results_path):
        print(f"ERROR: Results file not found: {results_path}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading results from {results_path}")
    data = load_results(results_path)

    meta = data["metadata"]
    print(f"  Device: {meta['device']}")
    print(f"  Sequences: {', '.join(meta['sequences'])}")
    print(f"  Methods: {', '.join(meta['methods'])}")
    print(f"  Strides: {meta['strides']}")
    print(f"  Total evaluations: {meta['totalFramesEvaluated']}")
    print(f"  Wall-clock time: {meta['totalWallClockSeconds']:.1f}s")

    print("\nGenerating figures...")
    fig_quality_vs_stride(data, output_dir)
    fig_latency_breakdown(data, output_dir)
    fig_pareto(data, output_dir)
    fig_per_sequence(data, output_dir)
    fig_iou_distributions(data, output_dir)
    fig_combined_summary(data, output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
