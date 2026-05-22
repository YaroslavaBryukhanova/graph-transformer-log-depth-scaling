# Models

Graph Retrieval Transformer architecture, training, and experiment scripts.

- **`transformer.py`** — `GraphRetrievalTransformer`: pointer-based node-level Transformer with edge_proj and IC auxiliary heads
- **`train.py`** — `train_retrieval_model()`: full training loop with AMP, cosine LR + warmup, early stopping, checkpoint saving
- **`evaluate.py`** — `evaluate_on_dataset()`: test evaluation with per-layer IC accuracy breakdown
- **`run_experiment_edge.py`** — Experiment A: sweep D×L with `use_edge_proj=True`
- **`run_experiment_noedge.py`** — Experiment A2: sweep D×L with `use_edge_proj=False` (ablation)

## Usage

```bash
# Run full experiment sweep with edge_proj
python models/run_experiment_edge.py

# Ablation: without edge_proj
python models/run_experiment_noedge.py

# Evaluate checkpoints on test set
python models/evaluate.py
```
