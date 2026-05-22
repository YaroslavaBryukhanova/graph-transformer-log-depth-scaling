import glob
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import (
    K_CHAINS, DECOYS_PER_CHAIN, DECOY_LENGTH, AUX_WEIGHT_IC,
)
from dataset_generation.graph_generator import compute_n_nodes
from plots.plot_training_curves import load_results_from_checkpoints

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    results_edge = load_results_from_checkpoints("checkpoints-multi-D")
    results_noedge = load_results_from_checkpoints("checkpoints-multi-D-noedge")

    if not results_edge or not results_noedge:
        print("Need both edge and no-edge checkpoint dirs.")
        return

    available_Ds = sorted(set(D for D, L in results_edge))
    available_Ls = sorted(set(L for D, L in results_edge))
    n_D = len(available_Ds)
    n_L = len(available_Ls)

    fig, axes = plt.subplots(2, n_D + 1, figsize=(5 * (n_D + 1), 9))
    layer_colors = plt.cm.viridis(np.linspace(0, 1, max(n_L, 2)))

    for row_idx, (grid, label) in enumerate([
        (results_edge,   'with edge_proj'),
        (results_noedge, 'no edge_proj'),
    ]):
        for col, D in enumerate(available_Ds):
            ax = axes[row_idx, col]
            N_D = compute_n_nodes(D)
            threshold = int(np.ceil(np.log2(D)))

            for idx, L in enumerate([l for l in available_Ls
                                      if (D, l) in grid]):
                item = grid[(D, L)]
                vh = item.get('val_acc_hist', [])
                lw = 2.5 if L == threshold else 1.5
                lbl = f"L={L}" + (" <- thr" if L == threshold else "")
                if vh:
                    ax.plot(range(1, len(vh)+1), vh,
                            color=layer_colors[idx], lw=lw, label=lbl)
                    ax.scatter([item['best_epoch']], [item['best_val_acc']],
                               color=layer_colors[idx], s=60, zorder=5,
                               edgecolors='black', linewidths=0.7)

            ax.axhline(1/N_D, color='gray', ls=':', alpha=0.6,
                       label=f'rand ({1/N_D:.1%})')
            ax.set_title(f'D={D}, thr>={threshold}  [{label}]', fontsize=9)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Val acc')
            ax.set_ylim(-0.05, 1.05)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        # Heatmap column
        ax = axes[row_idx, -1]
        heat = np.array([[grid.get((D, L), {}).get('best_val_acc', float('nan'))
                          for D in available_Ds] for L in available_Ls])
        im = ax.imshow(heat, vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
        plt.colorbar(im, ax=ax, label='Best val acc')
        ax.set_xticks(range(n_D))
        ax.set_xticklabels([f'D={D}' for D in available_Ds])
        ax.set_yticks(range(n_L))
        ax.set_yticklabels([f'L={L}' for L in available_Ls])
        ax.set_xlabel('Chain depth D')
        ax.set_ylabel('Model depth L')
        ax.set_title(f'Heatmap — {label}', fontsize=9)
        for i, L in enumerate(available_Ls):
            for j, D in enumerate(available_Ds):
                v = heat[i, j]
                thr = int(np.ceil(np.log2(D)))
                marker = "▲" if L >= thr else "▽"
                ax.text(j, i, f'{v:.2f}\n{marker}', ha='center', va='center',
                        fontsize=8, color='black' if 0.2 < v < 0.85 else 'white')

    plt.suptitle(
        f'edge_proj ablation: with vs without 1-hop aggregation (IC lambda={AUX_WEIGHT_IC})',
        fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'edge_proj_ablation.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {OUTPUT_DIR / 'edge_proj_ablation.png'}")

    # Delta table
    print("\nDelta accuracy (with_edge - no_edge):")
    print("      " + "  ".join(f"  D={D:>2}" for D in available_Ds))
    for L in available_Ls:
        row = f"  L={L}: "
        for D in available_Ds:
            acc_e  = results_edge.get((D, L), {}).get('best_val_acc', float('nan'))
            acc_ne = results_noedge.get((D, L), {}).get('best_val_acc', float('nan'))
            delta = acc_e - acc_ne
            thr = int(np.ceil(np.log2(D)))
            mark = "*" if L >= thr else " "
            row += f" {delta:+.3f}{mark}"
        print(row)
    print("  (* = at or above threshold, + means edge_proj helps)")


if __name__ == "__main__":
    main()
