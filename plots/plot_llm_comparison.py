import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import TRAIN_DEPTHS, MODEL_LAYERS

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)

# Hardcoded results from experiments (for reproducibility without re-running)
OUR_BEST = {
    2:  {'accuracy': 1.000, 'L': 1},
    4:  {'accuracy': 0.962, 'L': 2},
    8:  {'accuracy': 0.909, 'L': 5},
    16: {'accuracy': 0.902, 'L': 5},
}

LLM_RESULTS = {
    "Qwen2.5-3B": {
        2: {'accuracy': 0.40},
        4: {'accuracy': 0.31},
        8: {'accuracy': 0.20},
        16: {'accuracy': 0.22},
    },
    "Phi-3.5-mini": {
        2: {'accuracy': 0.58},
        4: {'accuracy': 0.50},
        8: {'accuracy': 0.30},
        16: {'accuracy': 0.44},
    },
}


def main():
    # Comparison table
    print(f"{'='*75}")
    print(f"  COMPARISON: Our Graph Transformer vs LLMs (Equations F1)")
    print(f"{'='*75}")
    print(f"{'':>25}  {'D=2':>8}  {'D=4':>8}  {'D=8':>8}  {'D=16':>8}")
    print(f"{'─'*75}")

    row = f"  {'Random (1/10)':>23}"
    for D in TRAIN_DEPTHS:
        row += f"  {'10.0%':>7}"
    print(row)
    print(f"{'─'*75}")

    row = f"  {'Ours (best L>=thr)':>23}"
    for D in TRAIN_DEPTHS:
        row += f"  {OUR_BEST[D]['accuracy']:>7.1%}"
    print(row)

    print(f"{'─'*75}")
    for name, res in LLM_RESULTS.items():
        row = f"  {name:>23}"
        for D in TRAIN_DEPTHS:
            row += f"  {res[D]['accuracy']:>7.1%}"
        print(row)

    # Bar chart
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(TRAIN_DEPTHS))
    n_models = 1 + len(LLM_RESULTS)
    width = 0.8 / max(n_models, 1)
    offset = 0

    # Our model
    ours_accs = [OUR_BEST[D]['accuracy'] for D in TRAIN_DEPTHS]
    bars = ax.bar(x + offset * width, ours_accs, width * 0.9,
                  label='Ours (Graph Transformer)', color='#2196F3',
                  edgecolor='black')
    for bar, acc in zip(bars, ours_accs):
        if acc > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{acc:.0%}', ha='center', fontsize=9, fontweight='bold')
    offset += 1

    # LLMs
    llm_colors = ['#FF9800', '#4CAF50', '#9C27B0', '#F44336']
    for i, (name, res) in enumerate(LLM_RESULTS.items()):
        accs = [res[D]['accuracy'] for D in TRAIN_DEPTHS]
        bars = ax.bar(x + offset * width, accs, width * 0.9,
                      label=name, color=llm_colors[i % len(llm_colors)],
                      edgecolor='black')
        for bar, acc in zip(bars, accs):
            if acc > 0.05:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{acc:.0%}', ha='center', fontsize=9)
        offset += 1

    ax.axhline(y=0.1, color='k', linestyle='--', alpha=0.4, linewidth=1,
               label='Random (1/10)')

    ax.set_xticks(x + width * (offset - 1) / 2)
    ax.set_xticklabels([f'D={D}' for D in TRAIN_DEPTHS])
    ax.set_ylabel('Accuracy')
    ax.set_title('Graph Retrieval: Specialized Model vs LLMs (Equations F1)',
                 fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'llm_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {OUTPUT_DIR / 'llm_comparison.png'}")


if __name__ == "__main__":
    main()
