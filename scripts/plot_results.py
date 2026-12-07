"""Render the headline comparison from the released aggregate metrics."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parents[1] / "results"
    report = json.loads((folder / "benchmark.json").read_bytes())
    names = ("official_qwen3_06b", "sft", report["selection"], "repair_b191", "repair_b247")
    rows = [report["models"][name] for name in names]
    fig, ax = plt.subplots(figsize=(12.2, 4.0), layout="constrained")
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    x = list(range(len(rows)))
    for index, (metric, label, color) in enumerate((
        ("success_rate", "Whole-task success", "#2457BD"),
        ("coverage", "Mean goal completion", "#17927C"),
    )):
        values = [row[metric] * 100 for row in rows]
        bars = ax.bar([i + (index - 0.5) * .27 for i in x], values,
                      width=.23, label=label, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=4, fontsize=10, color="#182230")
    ax.set_xticks(x, ["Qwen3-0.6B", "Full SFT", "Original dev-selected\ncompletion40 · B151", "Later repair\nB191", "Later repair\nB247"], fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0, pad=8, labelcolor="#344054")
    ax.grid(axis="y", color="#e6eaf0", linewidth=.8, zorder=0)
    ax.spines[:].set_visible(False)
    ax.set_title("ToolWOZ · 450 official test tasks", loc="left", fontsize=14, weight="bold", pad=12)
    ax.legend(loc="upper left", frameon=False, ncol=2, labelcolor="#182230")
    fig.savefig(folder / "benchmark.png", dpi=170)


if __name__ == "__main__":
    main()
