#!/usr/bin/env python3
"""
Plot Sinkhorn OT mask interpolation benchmark results.
Reads JSON files from benchmark_results/ and produces publication-quality figures.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.size'] = 11

RESULTS_DIR = os.path.expanduser("~/Documents/sinkhorn-swift/benchmark_results")
OUTPUT_DIR = RESULTS_DIR  # Save figures alongside JSON

EXAMPLES = ["breakdancer", "cups", "dog", "juggle", "skateboarder"]
COLORS = {
    "breakdancer": "#e41a1c",
    "cups": "#377eb8",
    "dog": "#4daf4a",
    "juggle": "#984ea3",
    "skateboarder": "#ff7f00",
}


def load_results():
    """Load all per-example JSON result files."""
    results = {}
    for name in EXAMPLES:
        path = os.path.join(RESULTS_DIR, f"{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[name] = json.load(f)
    return results


def plot_iou_vs_k(results):
    """
    Main figure: IoU percentiles vs K for each example.
    One subplot per example + one combined overlay.
    """
    n = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    # Per-example subplots
    for idx, (name, data) in enumerate(sorted(results.items())):
        ax = axes[idx]
        ks = [r["k"] for r in data["results"]]
        p01 = [r["iouP01"] for r in data["results"]]
        p05 = [r["iouP05"] for r in data["results"]]
        p50 = [r["iouP50"] for r in data["results"]]
        p95 = [r["iouP95"] for r in data["results"]]
        p99 = [r["iouP99"] for r in data["results"]]
        mean_iou = [r["iouMean"] for r in data["results"]]

        color = COLORS.get(name, "#333333")

        # Shaded bands for percentile ranges
        ax.fill_between(ks, p01, p99, alpha=0.08, color=color, label="p01–p99")
        ax.fill_between(ks, p05, p95, alpha=0.18, color=color, label="p05–p95")

        # Lines
        ax.plot(ks, p50, "-o", color=color, linewidth=2, markersize=5, label="Median IoU", zorder=5)
        ax.plot(ks, mean_iou, "--s", color=color, linewidth=1.5, markersize=4, alpha=0.7, label="Mean IoU", zorder=4)

        ax.set_title(name.capitalize(), fontsize=13, fontweight="bold")
        ax.set_xlabel("K (frames skipped)")
        ax.set_ylabel("IoU")
        ax.set_xlim(0.5, 10.5)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(1, 11))
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    # Combined overlay in last subplot
    ax = axes[n]
    for name, data in sorted(results.items()):
        ks = [r["k"] for r in data["results"]]
        p50 = [r["iouP50"] for r in data["results"]]
        color = COLORS.get(name, "#333333")
        ax.plot(ks, p50, "-o", color=color, linewidth=2, markersize=5, label=name.capitalize())

    ax.set_title("All Examples (Median IoU)", fontsize=13, fontweight="bold")
    ax.set_xlabel("K (frames skipped)")
    ax.set_ylabel("IoU")
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(1, 11))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle("Sinkhorn OT Mask Interpolation: IoU vs Frames Skipped (K)", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(OUTPUT_DIR, "iou_vs_k.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)


def plot_dice_vs_k(results):
    """Mean Dice score vs K, all examples on one plot."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for name, data in sorted(results.items()):
        ks = [r["k"] for r in data["results"]]
        dice = [r["diceMean"] for r in data["results"]]
        color = COLORS.get(name, "#333333")
        ax.plot(ks, dice, "-o", color=color, linewidth=2, markersize=6, label=name.capitalize())

    ax.set_title("Sinkhorn OT: Mean Dice vs Frames Skipped (K)", fontsize=13, fontweight="bold")
    ax.set_xlabel("K (frames skipped)", fontsize=12)
    ax.set_ylabel("Mean Dice Score", fontsize=12)
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(1, 11))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    fig.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "dice_vs_k.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)


def plot_iou_distributions(results):
    """
    Box plots of IoU distributions for each K, faceted by example.
    Shows the full spread of per-frame IoU values.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for idx, (name, data) in enumerate(sorted(results.items())):
        ax = axes[idx]
        color = COLORS.get(name, "#333333")

        box_data = []
        labels = []
        for r in data["results"]:
            box_data.append(r["allIoU"])
            labels.append(str(r["k"]))

        bp = ax.boxplot(
            box_data,
            tick_labels=labels,
            patch_artist=True,
            showfliers=False,  # Hide outliers for clarity
            medianprops=dict(color="black", linewidth=1.5),
            whiskerprops=dict(color=color, linewidth=1),
            capprops=dict(color=color, linewidth=1),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.4)

        ax.set_title(name.capitalize(), fontsize=12, fontweight="bold")
        ax.set_xlabel("K (frames skipped)")
        if idx == 0:
            ax.set_ylabel("IoU")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("IoU Distribution per K", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = os.path.join(OUTPUT_DIR, "iou_distributions.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close(fig)


def print_summary_table(results):
    """Print a summary table to stdout."""
    print("\n" + "=" * 90)
    print(f"{'Example':<15} {'K':>3}  {'N':>5}  {'p01':>6}  {'p05':>6}  {'p50':>6}  {'p95':>6}  {'p99':>6}  {'Mean':>6}  {'Dice':>6}")
    print("-" * 90)
    for name, data in sorted(results.items()):
        for r in data["results"]:
            print(f"{name:<15} {r['k']:>3}  {r['numSamples']:>5}  "
                  f"{r['iouP01']:>6.3f}  {r['iouP05']:>6.3f}  {r['iouP50']:>6.3f}  "
                  f"{r['iouP95']:>6.3f}  {r['iouP99']:>6.3f}  {r['iouMean']:>6.3f}  {r['diceMean']:>6.3f}")
        print("-" * 90)
    print("=" * 90)


def main():
    results = load_results()
    if not results:
        print(f"No result files found in {RESULTS_DIR}")
        return

    print(f"Loaded results for: {', '.join(sorted(results.keys()))}")

    print_summary_table(results)
    plot_iou_vs_k(results)
    plot_dice_vs_k(results)
    plot_iou_distributions(results)

    print("\nAll plots saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
