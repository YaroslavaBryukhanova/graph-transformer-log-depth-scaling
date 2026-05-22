import gc
import sys
import pickle
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import K_CHAINS, DECOYS_PER_CHAIN, DECOY_LENGTH, VALUE_VOCAB
from dataset_generation.graph_generator import compute_n_nodes, generate_dataset


class GraphRetrievalDataset(Dataset):
    """
    Pre-tensorized dataset with sparse edge storage.
    Stores edge lists instead of dense (N, N) adjacency matrices
    """

    def __init__(self, instances):
        self.N = instances[0]['N']
        D = instances[0]['query'][1]
        n = len(instances)
        E = instances[0]['graph'].number_of_edges()

        node_vals   = torch.zeros(n, self.N, dtype=torch.long)
        edges_u     = torch.zeros(n, E, dtype=torch.int32)
        edges_v     = torch.zeros(n, E, dtype=torch.int32)
        start_nodes = torch.zeros(n, dtype=torch.long)
        depths      = torch.zeros(n, dtype=torch.long)
        targets     = torch.zeros(n, dtype=torch.long)
        curricula   = torch.zeros(n, D, dtype=torch.long)

        for i, inst in enumerate(instances):
            G = inst['graph']
            values = inst['node_values']
            s, d = inst['query']

            for v in range(self.N):
                node_vals[i, v] = values[v]

            for j, (u, v) in enumerate(G.edges()):
                edges_u[i, j] = u
                edges_v[i, j] = v

            start_nodes[i] = s
            depths[i]      = d
            targets[i]     = inst['target']
            curricula[i]   = torch.tensor(inst['curriculum'], dtype=torch.long)

        self.node_vals   = node_vals
        self.edges_u     = edges_u
        self.edges_v     = edges_v
        self.start_nodes = start_nodes
        self.depths      = depths
        self.targets     = targets
        self.curricula   = curricula

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        # Build adj_mask on-the-fly from sparse edges
        adj_mask = torch.full((self.N, self.N), float('-inf'))
        diag = torch.arange(self.N)
        adj_mask[diag, diag] = 0.0  # self-loops
        adj_mask[self.edges_u[idx].long(), self.edges_v[idx].long()] = 0.0
        return (
            adj_mask,
            self.node_vals[idx],
            self.start_nodes[idx],
            self.depths[idx],
            self.targets[idx],
            self.curricula[idx],
        )

    def save(self, path):
        """Save dataset tensors to a .pt file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'N': torch.tensor(self.N),
            'node_vals': self.node_vals,
            'edges_u': self.edges_u,
            'edges_v': self.edges_v,
            'start_nodes': self.start_nodes,
            'depths': self.depths,
            'targets': self.targets,
            'curricula': self.curricula,
        }, path)
        print(f"Saved {len(self)} samples to {path}")

    @classmethod
    def load(cls, path):
        """Load dataset from a .pt file."""
        data = torch.load(path, map_location='cpu', weights_only=True)
        ds = cls.__new__(cls)
        ds.N           = data['N'].item()
        ds.node_vals   = data['node_vals']
        ds.edges_u     = data['edges_u']
        ds.edges_v     = data['edges_v']
        ds.start_nodes = data['start_nodes']
        ds.depths      = data['depths']
        ds.targets     = data['targets']
        ds.curricula   = data['curricula']
        print(f"Loaded {len(ds)} samples from {path}")
        return ds

    @classmethod
    def concat(cls, datasets):
        """Concatenate multiple datasets into one."""
        ds = cls.__new__(cls)
        ds.N           = datasets[0].N
        ds.node_vals   = torch.cat([d.node_vals for d in datasets])
        ds.edges_u     = torch.cat([d.edges_u for d in datasets])
        ds.edges_v     = torch.cat([d.edges_v for d in datasets])
        ds.start_nodes = torch.cat([d.start_nodes for d in datasets])
        ds.depths      = torch.cat([d.depths for d in datasets])
        ds.targets     = torch.cat([d.targets for d in datasets])
        ds.curricula   = torch.cat([d.curricula for d in datasets])
        return ds


def save_instances(instances, path):
    """Save raw graph instances to a pickle file for reproducibility."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(instances, f)
    print(f"Saved {len(instances)} instances to {path}")


def load_instances(path):
    """Load raw graph instances from a pickle file."""
    with open(path, 'rb') as f:
        instances = pickle.load(f)
    print(f"Loaded {len(instances)} instances from {path}")
    return instances


CHUNK_SIZE = 5000


def generate_and_save_all(data_dir="data", seed=42):
    """
    Generate all train and test sets and save to disk as .pt tensors.
    Generates in chunks of CHUNK_SIZE to keep memory usage low.
    """
    from dataset_generation.config import TRAIN_DEPTHS, NUM_TRAIN, NUM_TEST

    random.seed(seed)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    rand_transform = lambda val, step: random.randint(0, VALUE_VOCAB - 1)

    for D in TRAIN_DEPTHS:
        N = compute_n_nodes(D)
        print(f"\nD={D}: N={N} nodes per graph")

        for split, num_samples in [("train", NUM_TRAIN), ("test", NUM_TEST)]:
            save_path = data_dir / f"{split}_D{D}.pt"
            if save_path.exists():
                print(f"  {split} already exists: {save_path}")
                continue

            print(f"  Generating {num_samples:,} {split} samples (chunks of {CHUNK_SIZE})...")
            chunks = []
            for start in range(0, num_samples, CHUNK_SIZE):
                n = min(CHUNK_SIZE, num_samples - start)
                instances = generate_dataset(n, D=D, transform_fn=rand_transform)
                chunks.append(GraphRetrievalDataset(instances))
                del instances
                gc.collect()
                print(f"    {start + n:>7,} / {num_samples:,}")

            dataset = GraphRetrievalDataset.concat(chunks)
            del chunks
            gc.collect()
            dataset.save(save_path)
            del dataset
            gc.collect()

    print("\nAll datasets generated and saved.")


if __name__ == "__main__":
    generate_and_save_all()