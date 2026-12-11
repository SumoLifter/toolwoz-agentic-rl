"""Draw the Chinese ToolWOZ validation curves and GRPO rollout diagnostics."""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from plot_benchmark_256_zh import use_chinese_font


SERIES = (
    ("shared", "共同训练阶段", "#69778B"),
    ("repair", "20% 纠错奖励", "#275CBC"),
    ("completion40", "40% 整题奖励", "#8751A6"),
)
TICKS = [0, 24, 63, 95, 135, 191, 247, 303]
INK = "#14253D"
MUTED = "#495B72"


def layout(nrows, ncols, title, subtitle, height):
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(12.3, height), facecolor="white")
    fig.subplots_adjust(left=.09, right=.965, top=.77, bottom=.14, hspace=.53, wspace=.21)
    fig.text(.09, .94, title, fontsize=23, color=INK, weight="bold")
    fig.text(.09, .88, subtitle, fontsize=11, color=MUTED)
    for ax in axes.flat:
        ax.set_xlim(0, 310)
        ax.set_xticks(TICKS)
        ax.grid(axis="y", color="#DDE5EE", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, labelsize=9, labelcolor=MUTED, pad=5)
        ax.spines[:].set_visible(False)
        for batch in (24, 63, 135):
            ax.axvline(batch, color="#AAB8CA" if batch < 135 else "#7A879B",
                       linewidth=1, linestyle=":", zorder=1)
    for ax in axes[-1]:
        ax.set_xlabel("训练批次", fontsize=10, color=MUTED)
    return fig, axes


def show_legend(fig, lines):
    fig.legend(lines, [label for _, label, _ in SERIES], loc="upper left",
               bbox_to_anchor=(.08, .856), ncol=3, frameon=False,
               labelcolor=INK, fontsize=11, handlelength=2.3)


def validation_plot(data, folder):
    fig, axes = layout(3, 1, "固定验证集表现", "ToolWOZ · Qwen3-0.6B · 同一组 64 道验证题", 7.1)
    panels = (("correct", "整题成功数（满分 64）"), ("coverage", "平均目标完成率"),
              ("tokens", "每题平均助手输出（token）"))
    for ax, (metric, title) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=12, color=INK, weight="bold", loc="left", pad=7)
        lines = []
        for key, _, color in SERIES:
            rows = data[key]["validation"]
            if key != "shared":
                rows = [data["shared"]["validation"][-1], *rows]
            line, = ax.plot([r["step"] for r in rows], [r[metric] for r in rows],
                            color=color, lw=1.9, marker="o", markersize=3.4, zorder=3)
            lines.append(line)
        if metric == "coverage":
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if metric == "correct":
            show_legend(fig, lines)
            ax.set_ylim(20, 58)
            ax.set_yticks([24, 32, 40, 48, 56])
            ax.scatter([247], [49], s=45, ec="white", color=INK, zorder=5)
            ax.annotate("两组第 247 批均为 49/64", xy=(247,49), xytext=(205,55.0),
                        fontsize=10, color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", lw=.8, color=MUTED))
    fig.text(.09, .05, "圆点为实际验证记录。两条续训分支都从第 135 批检查点出发。",
             fontsize=10, color=MUTED)
    fig.savefig(folder / "training-validation.zh-CN.png", dpi=165)
    plt.close(fig)


def rollout_plot(data, folder):
    fig, axes = layout(3, 2, "GRPO 训练采样指标",
                       "ToolWOZ · 每批采样 32 段对话 · 最近 5 批滑动平均", 7.7)
    panels = (("success", "整题成功率"), ("coverage", "平均目标完成率"),
              ("length", "每段平均助手输出（token）"), ("repeat_actions", "每批重复调用数"),
              ("entropy", "策略熵"), ("kl", "KL 散度"))
    for i, (ax, (metric, title)) in enumerate(zip(axes.flat, panels)):
        ax.set_title(title, fontsize=12, color=INK, weight="bold", loc="left", pad=7)
        lines = []
        for key, _, color in SERIES:
            rows = data[key]["train"]
            segments = [[r for r in rows if lo < r["step"] <= hi]
                        for lo, hi in zip([0, *data["phase_boundaries"]], [*data["phase_boundaries"],303])]
            for part in filter(None, segments):
                values = [r[metric] for r in part]
                trend = [mean(values[max(0,j-4):j+1]) for j in range(len(values))]
                line, = ax.plot([r["step"] for r in part], trend, color=color, lw=1.6, zorder=3)
            lines.append(line)
        if metric in ("success", "coverage"):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i == 0:
            show_legend(fig, lines)
    fig.text(.09, .05, "奖励阶段切换时重新计算滑动平均。各批采样题目会变化，固定验证成绩见上一张图。",
             fontsize=10, color=MUTED)
    fig.savefig(folder / "training-rollouts.zh-CN.png", dpi=165)
    plt.close(fig)


def main():
    use_chinese_font()
    folder = Path(__file__).resolve().parents[1] / "results"
    data = json.loads((folder / "training-curves.json").read_bytes())
    validation_plot(data, folder)
    rollout_plot(data, folder)


if __name__ == "__main__":
    main()
