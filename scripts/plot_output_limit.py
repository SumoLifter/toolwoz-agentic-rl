"""Plot the aggregate 128/256-token ToolWOZ retest."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parents[1] / 'results'
    report = json.loads((folder / 'output-limit.json').read_text(encoding='utf-8'))
    models = report['models']
    names = ('b247_128', 'b247_256', 'official8b_128', 'official8b_256')
    labels = ('B247\n128 tokens', 'B247\n256 tokens', 'Official 8B\n128 tokens', 'Official 8B\n256 tokens')
    colors = ('#aabde2', '#2457bd', '#9acfc3', '#17927c')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout='constrained')
    fig.suptitle('ToolWOZ · 450 tasks · per-action output limit', x=.04, ha='left', fontsize=15, weight='bold')
    for ax, title, values, unit in (
        (axes[0], 'Whole-task success', [100 * models[n]['success_rate'] for n in names], '%'),
        (axes[1], 'Tasks ending at output limit', [models[n]['endings'].get('output_limit', 0) for n in names], ''),
    ):
        bars = ax.bar(range(4), values, color=colors, width=.62, zorder=3)
        ax.bar_label(bars, labels=[f'{v:.2f}%' if unit else str(v) for v in values], padding=4, fontsize=10)
        ax.set_title(title, loc='left', fontsize=12, weight='bold')
        ax.set_xticks(range(4), labels, fontsize=9)
        ax.set_ylim(0, 100 if unit else max(values) * 1.25)
        ax.grid(axis='y', color='#e6eaf0', linewidth=.8, zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor='#344054')
    fig.savefig(folder / 'output-limit.png', dpi=170, facecolor='white')


if __name__ == '__main__':
    main()
