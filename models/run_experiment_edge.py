import sys
import random
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import (
    TRAIN_DEPTHS, MODEL_LAYERS, NUM_TRAIN, NUM_TEST,
    K_CHAINS, DECOYS_PER_CHAIN, DECOY_LENGTH, VALUE_VOCAB,
    D_MODEL, NHEAD, LR, BATCH_SIZE, DROPOUT, WEIGHT_DECAY,
    LABEL_SMOOTHING, AUX_WEIGHT_IC, EPOCHS_MAX, EARLY_STOP_PATIENCE,
)
from dataset_generation.graph_generator import compute_n_nodes, generate_dataset
from dataset_generation.dataset import GraphRetrievalDataset
from models.train import train_retrieval_model

# Reproducibility
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

CHECKPOINT_DIR = Path("checkpoints-multi-D")
CHECKPOINT_DIR.mkdir(exist_ok=True)
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

RAND_TRANSFORM = lambda val, step: random.randint(0, VALUE_VOCAB - 1)


def main():
    print(f"Sweep: D in {TRAIN_DEPTHS},  L in {MODEL_LAYERS}")
    print(f"Config: k={K_CHAINS}, decoys={DECOYS_PER_CHAIN}x{DECOY_LENGTH}, VALUE_VOCAB={VALUE_VOCAB}")
    print(f"Train:  lr={LR}, batch={BATCH_SIZE}, epochs={EPOCHS_MAX}, patience={EARLY_STOP_PATIENCE}")
    print(f"Model:  d_model={D_MODEL}, nhead={NHEAD}, dropout={DROPOUT}, wd={WEIGHT_DECAY}")
    print(f"IC:     aux_weight={AUX_WEIGHT_IC}")
    print(f"Data:   {NUM_TRAIN:,} train / {NUM_TEST:,} test per depth\n")

    for D in TRAIN_DEPTHS:
        N = compute_n_nodes(D)
        thresh = int(np.ceil(np.log2(D)))
        print(f"  D={D:>2}  N={N:>3} nodes  threshold L>={thresh}  random={1/N:.1%}")

    results_grid = {}

    for D_TRAIN in TRAIN_DEPTHS:
        N_nodes = compute_n_nodes(D_TRAIN)
        threshold = int(np.ceil(np.log2(D_TRAIN)))

        print(f"\n{'='*60}")
        print(f"  D={D_TRAIN}  (N={N_nodes} nodes, need L>={threshold})")
        print(f"{'='*60}")

        # Load or generate training data
        train_path = DATA_DIR / f"train_D{D_TRAIN}.pt"
        if train_path.exists():
            train_ds = GraphRetrievalDataset.load(train_path)
        else:
            print(f"Generating {NUM_TRAIN:,} train samples for D={D_TRAIN} (chunked)...")
            chunks = []
            for start in range(0, NUM_TRAIN, 5000):
                n = min(5000, NUM_TRAIN - start)
                instances = generate_dataset(n, D=D_TRAIN, transform_fn=RAND_TRANSFORM)
                chunks.append(GraphRetrievalDataset(instances))
                del instances
            train_ds = GraphRetrievalDataset.concat(chunks)
            del chunks
            train_ds.save(train_path)

        for L in MODEL_LAYERS:
            note = "THRESHOLD" if L == threshold else \
                   "below" if L < threshold else "above"
            print(f"\n  -- L={L}  ({note}) --")

            model, train_hist, val_hist, path_hist, ic_hist, best_ep = train_retrieval_model(
                D                       = D_TRAIN,
                dataset                 = train_ds,
                num_layers              = L,
                use_adj_mask            = False,
                use_edge_proj           = True,
                epochs                  = EPOCHS_MAX,
                d_model                 = D_MODEL,
                nhead                   = NHEAD,
                lr                      = LR,
                batch_size              = BATCH_SIZE,
                dropout                 = DROPOUT,
                weight_decay            = WEIGHT_DECAY,
                label_smoothing         = LABEL_SMOOTHING,
                aux_weight              = AUX_WEIGHT_IC,
                early_stopping_patience = EARLY_STOP_PATIENCE,
                checkpoint_dir          = CHECKPOINT_DIR,
            )
            results_grid[(D_TRAIN, L)] = {
                'train_acc_hist': train_hist,
                'val_acc_hist'  : val_hist,
                'path_acc_hist' : path_hist,
                'ic_step_hist'  : ic_hist,
                'best_val_acc'  : max(val_hist),
                'best_path_acc' : max(path_hist),
                'best_epoch'    : best_ep,
            }

        del train_ds

        # Per-D summary
        print(f"\n  RESULTS D={D_TRAIN}  (threshold L>={threshold}):")
        for L in MODEL_LAYERS:
            acc = results_grid[(D_TRAIN, L)]['best_val_acc']
            pa  = results_grid[(D_TRAIN, L)]['best_path_acc']
            ep  = results_grid[(D_TRAIN, L)]['best_epoch']
            mark = " <- THRESHOLD" if L == threshold else ""
            print(f"    L={L}: acc={acc:.3f}  path={pa:.3f}  ep={ep:3d}  {mark}")

    # Global summary table
    print(f"\n{'='*70}")
    print(f"FINAL SUMMARY — step-function hypothesis")
    print(f"{'='*70}")
    header = "      " + "  ".join(f"D={D:>2}" for D in TRAIN_DEPTHS)
    print(header)
    for L in MODEL_LAYERS:
        row = f"  L={L}: "
        for D in TRAIN_DEPTHS:
            acc = results_grid.get((D, L), {}).get('best_val_acc', float('nan'))
            thr = int(np.ceil(np.log2(D)))
            mark = "*" if L >= thr else " "
            row += f" {acc:.3f}{mark} "
        print(row)
    print("  (* = above or at threshold)")


if __name__ == "__main__":
    main()
