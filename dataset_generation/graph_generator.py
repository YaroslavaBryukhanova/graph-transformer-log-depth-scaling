import sys
import random
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import K_CHAINS, DECOYS_PER_CHAIN, DECOY_LENGTH, VALUE_VOCAB


def compute_n_nodes(D, k=K_CHAINS, num_decoys_per_chain=DECOYS_PER_CHAIN, decoy_length=DECOY_LENGTH):
    """Total number of nodes in a graph with k chains of depth D."""
    chain_nodes = k * (D + 1)
    decoy_nodes = k * num_decoys_per_chain * decoy_length
    return chain_nodes + decoy_nodes


def generate_graph_retrieval_decoy(D, k=K_CHAINS,
        num_decoys_per_chain=DECOYS_PER_CHAIN,
        decoy_length=DECOY_LENGTH,
        value_vocab_size=VALUE_VOCAB,
        transform_fn=None):
    """
    Generate one graph instance with k disjoint chains of depth D.

    Node IDs are randomly shuffled so that chain positions cannot be
    inferred from the ID alone (no sequential-ID shortcut).

    Returns a dict with:
        graph, node_values, logical_paths, logical_edges,
        chosen_chain_idx, target, query, curriculum, N, all_chain_nodes
    """
    N = compute_n_nodes(D, k, num_decoys_per_chain, decoy_length)
    required_chain_nodes = k * (D + 1)

    G = nx.DiGraph()
    nodes = list(range(N))
    G.add_nodes_from(nodes)

    node_values = {v: random.randint(0, value_vocab_size - 1) for v in nodes}

    # Shuffle node IDs so chain positions are random
    shuffled = random.sample(nodes, len(nodes))
    chain_pool = shuffled[:required_chain_nodes]
    decoy_pool = shuffled[required_chain_nodes:]

    logical_paths = []
    logical_edges = set()
    all_chain_nodes = set()

    for c in range(k):
        start = c * (D + 1)
        chain = chain_pool[start : start + D + 1]

        for i in range(D):
            G.add_edge(chain[i], chain[i + 1])
            logical_edges.add((chain[i], chain[i + 1]))

            if transform_fn is not None:
                node_values[chain[i + 1]] = transform_fn(
                    node_values[chain[i]], i
                )

        all_chain_nodes.update(chain)
        logical_paths.append(chain)

    # Decoy branches from random non-target chain nodes
    decoy_idx = 0
    for path in logical_paths:
        branch_points = list(path[:-1])
        for _ in range(num_decoys_per_chain):
            bp = random.choice(branch_points)
            prev = bp
            for _ in range(decoy_length):
                d_node = decoy_pool[decoy_idx]
                decoy_idx += 1
                G.add_edge(prev, d_node)
                prev = d_node

    assert decoy_idx == len(decoy_pool), f"Bug: not all decoy nodes consumed"

    # Choose a random chain as the query
    chosen_idx = random.randint(0, k - 1)
    chosen_path = logical_paths[chosen_idx]
    start_node = chosen_path[0]
    target_node = chosen_path[-1]
    curriculum = chosen_path[1:]

    return {
        'graph': G,
        'node_values': node_values,
        'logical_paths': logical_paths,
        'logical_edges': logical_edges,
        'chosen_chain_idx': chosen_idx,
        'target': target_node,
        'query': (start_node, D),
        'curriculum': curriculum,
        'N': N,
        'all_chain_nodes': all_chain_nodes,
    }


def generate_dataset(num_samples, D, k=K_CHAINS,
        num_decoys_per_chain=DECOYS_PER_CHAIN,
        decoy_length=DECOY_LENGTH,
        value_vocab_size=VALUE_VOCAB,
        transform_fn=None):
    """Generate a list of graph instances."""
    return [
        generate_graph_retrieval_decoy(
            D, k, num_decoys_per_chain, decoy_length,
            value_vocab_size, transform_fn
        )
        for _ in range(num_samples)
    ]


if __name__ == "__main__":
    rand_transform = lambda val, step: random.randint(0, VALUE_VOCAB - 1)

    for D in [2, 4, 8, 16]:
        N = compute_n_nodes(D)
        inst = generate_graph_retrieval_decoy(D, transform_fn=rand_transform)
        print(f"D={D}: N={N}, edges={inst['graph'].number_of_edges()}, "
              f"target={inst['target']}, chain={inst['curriculum']}")
