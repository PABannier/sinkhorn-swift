#!/usr/bin/env python3
"""
Creates mosaic figures showing predicted masks from all methods side by side.
10 rows x 11 columns: ground truth + 10 methods.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- Config ---
MASKS_DIR = os.path.expanduser(
    "~/Documents/sinkhorn-swift/benchmark_suite_results/masks"
)
FRAMES_DIR = os.path.expanduser(
    "~/Documents/edgetam-swift/benchmark/ground_truth"
)
OUTPUT_DIR = os.path.expanduser(
    "~/Documents/sinkhorn-swift/benchmark_suite_results"
)

COLUMNS = [
    "ground_truth",
    "flow-bidir-med",
    "flow-occ-med",
    "flow-apple-high",
    "flow-apple-med",
    "flow-apple-low",
    "mask-blend",
    "sinkhorn-512",
    "sinkhorn-256",
    "mask-hold",
    "flow-lk-metal",
]

COLUMN_LABELS = {
    "ground_truth": "Ground Truth",
    "flow-bidir-med": "Bidir Flow",
    "flow-occ-med": "Occ-Aware",
    "flow-apple-high": "Apple (high)",
    "flow-apple-med": "Apple (med)",
    "flow-apple-low": "Apple (low)",
    "mask-blend": "Mask Blend",
    "sinkhorn-512": "Sinkhorn-512",
    "sinkhorn-256": "Sinkhorn-256",
    "mask-hold": "Mask Hold",
    "flow-lk-metal": "Lucas-Kanade",
}

HIGH_EXAMPLES = [
    ("cups", 289), ("cups", 9),
    ("dog", 89), ("dog", 161),
    ("breakdancer", 33), ("breakdancer", 113),
    ("skateboarder", 137), ("skateboarder", 53),
    ("juggle", 177), ("juggle", 101),
]

LOW_EXAMPLES = [
    ("juggle", 90), ("juggle", 14),
    ("breakdancer", 143), ("breakdancer", 239),
    ("skateboarder", 119), ("skateboarder", 35),
    ("cups", 251), ("cups", 67),
    ("dog", 117), ("dog", 283),
]


def load_frame(seq, frame_idx):
    path = os.path.join(FRAMES_DIR, seq, f"frame_{frame_idx + 1}.jpg")
    if os.path.exists(path):
        return np.array(Image.open(path))
    return None


def load_mask(group, seq, frame_idx, method):
    path = os.path.join(MASKS_DIR, group, f"{seq}_{frame_idx}", f"{method}.png")
    if os.path.exists(path):
        return np.array(Image.open(path).convert("L"))
    return None


def overlay(frame, mask, color=(40, 220, 40), alpha=0.45):
    out = frame.copy().astype(np.float32)
    fg = mask > 127
    for c in range(3):
        out[:, :, c] = np.where(fg, out[:, :, c] * (1 - alpha) + color[c] * alpha, out[:, :, c])
    return np.clip(out, 0, 255).astype(np.uint8)


def make_mosaic(examples, group, output_path):
    n_rows = len(examples)
    n_cols = len(COLUMNS)

    # Aspect ratio: frames are 1280x720 = 16:9
    cell_w = 2.0
    cell_h = cell_w * 9 / 16

    fig_w = n_cols * cell_w
    fig_h = n_rows * cell_h

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(fig_w, fig_h),
    )
    fig.subplots_adjust(left=0, right=1, top=0.965, bottom=0.002,
                        wspace=0.006, hspace=0.006)

    gt_color = (40, 220, 40)
    pred_color = (60, 140, 255)

    for row, (seq, frame_idx) in enumerate(examples):
        frame = load_frame(seq, frame_idx)

        for col, method in enumerate(COLUMNS):
            ax = axes[row, col]
            mask = load_mask(group, seq, frame_idx, method)

            if frame is not None and mask is not None:
                c = gt_color if method == "ground_truth" else pred_color
                vis = overlay(frame, mask, color=c, alpha=0.45)
                ax.imshow(vis, aspect="auto")
            elif frame is not None:
                ax.imshow(frame, aspect="auto")
            else:
                ax.set_facecolor("#222")

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            # Column titles on first row only
            if row == 0:
                label = COLUMN_LABELS.get(method, method)
                weight = "bold" if method == "ground_truth" else "normal"
                fcolor = "#1a7a1a" if method == "ground_truth" else "#222"
                ax.set_title(label, fontsize=9, fontweight=weight, color=fcolor, pad=4)

    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor="white", pad_inches=0.03)
    print(f"  Saved {output_path} ({os.path.getsize(output_path) / 1024:.0f} KB)")
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Generating high concordance mosaic...")
    make_mosaic(
        HIGH_EXAMPLES, "high",
        os.path.join(OUTPUT_DIR, "examples_high_concordance.png"),
    )

    print("Generating low concordance mosaic...")
    make_mosaic(
        LOW_EXAMPLES, "low",
        os.path.join(OUTPUT_DIR, "examples_low_concordance.png"),
    )

    print("Done!")


if __name__ == "__main__":
    main()
