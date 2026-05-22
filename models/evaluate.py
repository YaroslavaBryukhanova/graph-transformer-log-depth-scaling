import torch
from torch.utils.data import DataLoader

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.dataset import GraphRetrievalDataset


@torch.no_grad()
def evaluate_on_dataset(model, instances=None, dataset=None, batch_size=256, device=None):
    """
    Evaluate a trained model on a set of graph instances.

    Returns:
        (accuracy, path_accuracy, per_layer_acc)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()
    if dataset is None:
        dataset = GraphRetrievalDataset(instances)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    correct = path_correct = total = 0
    layer_correct = None

    for adj_mask_t, node_vals, start_nodes, depths, targets, curriculum in loader:
        adj_mask_t  = adj_mask_t.to(device)
        node_vals   = node_vals.to(device)
        start_nodes = start_nodes.to(device)
        targets     = targets.to(device)
        curriculum  = curriculum.to(device)

        logits, aux_logits = model(node_vals, adj_mask_t, start_nodes)

        final_ok = (logits.argmax(-1) == targets)
        correct += final_ok.sum().item()

        if layer_correct is None:
            layer_correct = [0] * len(aux_logits)
        chain_ok = final_ok.clone()
        for i, aux in enumerate(aux_logits):
            if i < curriculum.shape[1]:
                step_ok = (aux.argmax(-1) == curriculum[:, i])
                layer_correct[i] += step_ok.sum().item()
                chain_ok = chain_ok & step_ok
        path_correct += chain_ok.sum().item()
        total += targets.size(0)

    acc      = correct / total if total > 0 else 0.0
    path_acc = path_correct / total if total > 0 else 0.0
    per_layer = [c / total for c in layer_correct] if layer_correct else []
    return acc, path_acc, per_layer


if __name__ == "__main__":
    import glob
    import numpy as np
    from dataset_generation.config import (
        TRAIN_DEPTHS, MODEL_LAYERS, K_CHAINS, DECOYS_PER_CHAIN,
        DECOY_LENGTH, VALUE_VOCAB, D_MODEL, NHEAD, NUM_TEST,
    )
    from dataset_generation.graph_generator import compute_n_nodes
    from dataset_generation.dataset import load_instances
    from models.transformer import GraphRetrievalTransformer
    import random

    random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CHECKPOINT_DIR = Path("checkpoints-multi-D")
    DATA_DIR = Path("data")

    print("=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)

    best_paths = sorted(glob.glob(str(CHECKPOINT_DIR / "best_D*_L*_full_aux*.pt")))
    for bpath in best_paths:
        ckpt = torch.load(bpath, map_location=device, weights_only=True)
        D_r, L_r = ckpt['D'], ckpt['num_layers']
        N = compute_n_nodes(D_r)

        model = GraphRetrievalTransformer(
            VALUE_VOCAB, N, d_model=D_MODEL, nhead=NHEAD,
            num_layers=L_r, dropout=0.0, use_adj_mask=False,
        ).to(device)
        model.load_state_dict(ckpt['model_state'])

        test_path = DATA_DIR / f"test_D{D_r}.pt"
        if test_path.exists():
            test_ds = GraphRetrievalDataset.load(test_path)
        else:
            test_path_pkl = DATA_DIR / f"test_D{D_r}.pkl"
            if test_path_pkl.exists():
                test_data = load_instances(test_path_pkl)
                test_ds = GraphRetrievalDataset(test_data)
            else:
                from dataset_generation.graph_generator import generate_dataset
                RAND_TRANSFORM = lambda val, step: random.randint(0, VALUE_VOCAB - 1)
                test_data = generate_dataset(NUM_TEST, D=D_r, transform_fn=RAND_TRANSFORM)
                test_ds = GraphRetrievalDataset(test_data)

        acc, path_acc, per_layer = evaluate_on_dataset(model, dataset=test_ds, device=device)
        layer_str = "  ".join(f"v{i+1}={a:.3f}" for i, a in enumerate(per_layer) if i < D_r)
        print(f"  D={D_r}, L={L_r}: test={acc:.3f}  path={path_acc:.3f}  IC:[{layer_str}]")
