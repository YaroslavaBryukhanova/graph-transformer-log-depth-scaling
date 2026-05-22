import glob
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import (
    TRAIN_DEPTHS, MODEL_LAYERS, K_CHAINS, DECOYS_PER_CHAIN,
    DECOY_LENGTH, D_MODEL, NHEAD, AUX_WEIGHT_IC,
)
from dataset_generation.graph_generator import compute_n_nodes

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_results_from_checkpoints(checkpoint_dir):
    """Load all best checkpoint results from a directory."""
    patterns = [
        str(Path(checkpoint_dir) / "best_D*_L*_full_aux*.pt"),
        str(Path(checkpoint_dir) / "best_D*_L*_full_edge_aux*.pt"),
        str(Path(checkpoint_dir) / "best_D*_L*_full_noedge_aux*.pt"),
    ]
    best_paths = sorted({path for pattern in patterns for path in glob.glob(pattern)})

    loaded = {}
    for bpath in best_paths:
        ckpt = torch.load(bpath, map_location='cpu', weights_only=True)
        key = (ckpt['D'], ckpt['num_layers'])
        loaded[key] = {
            'D': ckpt['D'],
            'num_layers': ckpt['num_layers'],
            'best_val_acc': ckpt['val_acc'],
            'best_epoch': ckpt['epoch'],
            'val_acc_hist': ckpt.get('val_acc_hist', []),
            'path_acc_hist': ckpt.get('path_acc_hist', []),
            'ic_step_hist': ckpt.get('ic_step_hist', {}),
        }
    print(f"Loaded {len(loaded)} run(s) from {checkpoint_dir}")
    return loaded


def plot_training_curves_and_heatmap(results, save_prefix="h1_multi_D"):
    """
    Figure 1: Training curves (one panel per D) + step-function bar chart.
    Figure 2: Accuracy heatmap.
    """
    available_Ds = sorted(set(D for D, L in results))
    available_Ls = sorted(set(L for D, L in results))
    n_D = len(available_Ds)
    n_L = len(available_Ls)

    layer_colors = plt.cm.viridis(np.linspace(0, 1, max(n_L, 2)))

    # Training curves + bar chart 
    fig_cols = n_D + 1
    fig, axes = plt.subplots(1, fig_cols, figsize=(6 * fig_cols, 5))
    if fig_cols == 1:
        axes = [axes]

    for col, D in enumerate(available_Ds):
        ax = axes[col]
        N_D = compute_n_nodes(D)
        threshold = int(np.ceil(np.log2(D)))

        for idx, L in enumerate([l for l in available_Ls if (D, l) in results]):
            item = results[(D, L)]
            lw = 2.5 if L == threshold else 1.5
            ls = '--' if L < threshold else '-'
            label = f"L={L}" + (" <- thr" if L == threshold else "")
            vh = item.get('val_acc_hist', [])
            if vh:
                ax.plot(range(1, len(vh)+1), vh,
                        color=layer_colors[idx], lw=lw, ls=ls, label=label)
                ax.scatter([item['best_epoch']], [item['best_val_acc']],
                           color=layer_colors[idx], s=70, zorder=5,
                           edgecolors='black', linewidths=0.8)
            else:
                ax.scatter([item.get('best_epoch', 0)], [item['best_val_acc']],
                           color=layer_colors[idx], s=90, zorder=5, label=label,
                           edgecolors='black', linewidths=1)

        ax.axhline(1/N_D, color='gray', ls=':', alpha=0.6,
                   label=f'rand ({1/N_D:.1%})')
        ax.set_title(f'D={D}  (N={N_D}, thr L>={threshold})')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Val accuracy')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Bar chart
    ax = axes[-1]
    bar_width = 0.8 / max(n_L, 1)
    x_offsets = np.arange(n_D)
    for idx, L in enumerate(available_Ls):
        accs = [results.get((D, L), {}).get('best_val_acc', 0) for D in available_Ds]
        offsets = x_offsets + (idx - n_L / 2 + 0.5) * bar_width
        ax.bar(offsets, accs, width=bar_width * 0.9,
               color=layer_colors[idx], edgecolor='black', alpha=0.85,
               label=f'L={L}')

    ax.set_xticks(x_offsets)
    ax.set_xticklabels([f'D={D}' for D in available_Ds])
    ax.set_ylabel('Best val accuracy')
    ax.set_title('Step-function: H1')
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, title='L')
    ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'd_model={D_MODEL}, nhead={NHEAD}, IC lambda={AUX_WEIGHT_IC}',
        fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'{save_prefix}.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {OUTPUT_DIR / f'{save_prefix}.png'}")

    # Heatmap
    if n_D > 1:
        fig, ax = plt.subplots(figsize=(max(6, n_D * 1.5), max(4, n_L * 0.8)))
        heat = np.array([[results.get((D, L), {}).get('best_val_acc', float('nan'))
                          for D in available_Ds] for L in available_Ls])
        im = ax.imshow(heat, vmin=0, vmax=1, cmap='RdYlGn', aspect='auto')
        plt.colorbar(im, ax=ax, label='Best val accuracy')
        ax.set_xticks(range(n_D))
        ax.set_xticklabels([f'D={D}' for D in available_Ds])
        ax.set_yticks(range(n_L))
        ax.set_yticklabels([f'L={L}' for L in available_Ls])
        ax.set_xlabel('Chain depth D')
        ax.set_ylabel('Model depth L')
        ax.set_title('Accuracy heatmap')
        for i, L in enumerate(available_Ls):
            for j, D in enumerate(available_Ds):
                v = heat[i, j]
                thr = int(np.ceil(np.log2(D)))
                marker = "▲" if L >= thr else "▽"
                ax.text(j, i, f'{v:.2f}\n{marker}', ha='center', va='center',
                        fontsize=9, color='black' if 0.3 < v < 0.85 else 'white')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f'{save_prefix}_heatmap.png',
                    dpi=150, bbox_inches='tight')
        plt.show()
        print(f"Saved {OUTPUT_DIR / f'{save_prefix}_heatmap.png'}")


def plot_ic_emergence(results, save_name="sequential_emergence.png"):
    """Plot per-layer IC accuracy over training (sequential emergence)."""
    available_Ds = sorted(set(D for D, L in results))

    ic_models = {(D, L): item for (D, L), item in results.items()
                 if item.get('ic_step_hist') and len(item['ic_step_hist']) > 0}

    if not ic_models:
        print("No IC step history found — skipping emergence plot.")
        return

    plot_keys = []
    for D in available_Ds:
        threshold = int(np.ceil(np.log2(D)))
        candidates = sorted([(D, L) for (d, L) in ic_models if d == D],
                            key=lambda k: k[1])
        at_thr = [(D, L) for (D, L) in candidates if L == threshold]
        plot_keys.append(at_thr[0] if at_thr else candidates[-1])

    n_plots = len(plot_keys)
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 4.5), squeeze=False)

    for ax_idx, (D, L) in enumerate(plot_keys):
        ax = axes[0, ax_idx]
        ic_hist = ic_models[(D, L)]['ic_step_hist']
        n_steps = len(ic_hist)
        step_colors = plt.cm.RdYlGn(np.linspace(0.8, 0.15, max(n_steps, 2)))

        for step_idx in range(n_steps):
            accs = ic_hist.get(step_idx, ic_hist.get(str(step_idx), []))
            if accs:
                ax.plot(range(1, len(accs)+1), accs,
                        lw=2.5, color=step_colors[step_idx],
                        label=f'v_{step_idx+1} (IC head {step_idx+1})')

        vh = results[(D, L)].get('val_acc_hist', [])
        if vh:
            ax.plot(range(1, len(vh)+1), vh, lw=2, color='black',
                    ls='--', alpha=0.6, label='final output')

        ax.axhline(0.5, color='gray', ls=':', alpha=0.5)
        ax.set_title(f'Sequential emergence: D={D}, L={L}')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('IC accuracy')
        ax.legend(fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    plt.suptitle('IC emergence: v_1 crosses 0.5 before v_2, v_2 before v_3, ...',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / save_name, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved {OUTPUT_DIR / save_name}")


def main():
    # Load results from checkpoints
    results_edge = load_results_from_checkpoints("checkpoints-multi-D")
    if not results_edge:
        print("No edge_proj checkpoint results found.")
        return

    plot_training_curves_and_heatmap(results_edge, save_prefix="h1_multi_D")
    plot_ic_emergence(results_edge)


if __name__ == "__main__":
    main()
