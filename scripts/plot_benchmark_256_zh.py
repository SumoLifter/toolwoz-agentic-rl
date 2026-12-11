"""Render the Chinese README comparison from the 256-token evaluation results."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


ROWS = (
    ("official_qwen3_8b", "官方 Qwen3-8B", "Qwen3-8B 模拟客户", "#69778B"),
    ("repair_b247", "Qwen3-0.6B · 纠错第 247 批", "Qwen3-8B 模拟客户", "#275CBC"),
    ("repair_b303", "Qwen3-0.6B · 纠错第 303 批", "Qwen3-8B 模拟客户", "#275CBC"),
    ("completion40_b303", "Qwen3-0.6B · 40% 整题奖励第 303 批", "Qwen3-8B 模拟客户", "#8751A6"),
    ("repair_b247_longcat25", "Qwen3-0.6B · 纠错第 247 批", "LongCat-2.5 模拟客户", "#087D70"),
)


def use_chinese_font():
    font_path = os.environ.get("TOOLWOZ_CJK_FONT")
    if not font_path and os.name == "nt":
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        font_path = fonts / "msyh.ttc"
        if font_path.is_file():
            font_manager.fontManager.addfont(fonts / "msyhbd.ttc")
        else:
            font_path = None
    if font_path:
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
        return
    for family in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC"):
        if family in font_manager.get_font_names():
            plt.rcParams["font.family"] = family
            return
    raise RuntimeError("Install a Simplified Chinese font or set TOOLWOZ_CJK_FONT to its file path.")


def main():
    use_chinese_font()
    folder = Path(__file__).resolve().parents[1] / "results"
    report = json.loads((folder / "reward-continuation.json").read_bytes())
    protocol = report["protocol"]
    results = [report["models"][key] for key, *_ in ROWS]
    n = protocol["tasks"]
    assert all(r["n"] == n for r in results)

    fig = plt.figure(figsize=(12.3, 5.8), facecolor="white")
    grid = fig.add_gridspec(1, 3, left=.055, right=.965, top=.70, bottom=.18,
                            width_ratios=[1.04, 1.37, 1.22], wspace=.12)
    labels, success, coverage = (fig.add_subplot(grid[0, i]) for i in range(3))
    ink, muted, grid_color = "#14253D", "#495B72", "#DDE5EE"

    fig.text(.055, .915, "ToolWOZ 官方测试集表现", fontsize=24, weight="bold", color=ink)
    cap = protocol["assistant_action_max_tokens"]
    fig.text(.055, .837, f"{n} 道题 · 助手单次输出上限 {cap} token", fontsize=12, color=muted)

    for ax in (labels, success, coverage):
        ax.set_ylim(len(ROWS) - .48, -.52)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    labels.axis("off")
    labels.set_title("助手模型与模拟客户", loc="left", color=ink, fontsize=12, weight="bold", pad=12)
    for i, (key, model, customer, color) in enumerate(ROWS):
        labels.text(.0, i-.1, model, fontsize=12, color=ink, weight="bold", va="center")
        labels.text(.0, i+.22, customer, fontsize=10, color=color if key == "repair_b247_longcat25" else muted, va="center")

    for ax, metric, title in ((success, "success_rate", "整题成功率"),
                              (coverage, "coverage", "平均目标完成率")):
        ax.set_xlim(0, 103)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.tick_params(axis="x", length=0, pad=8, labelsize=9, labelcolor=muted)
        ax.grid(axis="x", color=grid_color, linewidth=.8, zorder=0)
        ax.set_title(title, loc="left", color=ink, fontsize=13, weight="bold", pad=12)
        for i, (result, (_, _, _, color)) in enumerate(zip(results, ROWS)):
            value = result[metric] * 100
            ax.barh(i, value, height=.43, color=color, zorder=3)
            if metric == "success_rate":
                ax.text(value+2.4, i-.11, f"{value:.2f}%", color=ink, weight="bold", fontsize=11, va="center")
                ax.text(value+2.4, i+.16, f"{result['success']}/{n} 题", color=muted, fontsize=9, va="center")
            else:
                ax.text(value+2.4, i, f"{value:.2f}%", color=ink, weight="bold", fontsize=11, va="center")

    fig.text(.055, .052, "整题成功要求全部工具目标匹配。平均目标完成率按题平均。", fontsize=10, color=muted)
    fig.savefig(folder / "benchmark-256.zh-CN.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
