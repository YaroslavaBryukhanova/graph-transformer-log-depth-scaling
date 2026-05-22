import math
import sys
import random
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

K_CHAINS = 2
DECOYS_PER_CHAIN = 4
DECOY_LENGTH = 3
DEPTHS_TO_PLOT = [2, 4]

OUTPUT_DIR = Path("plots")
OUTPUT_DIR.mkdir(exist_ok=True)


def build_graph(D, seed=42):
    """Build the same stylized graph figure used in the thesis paper."""
    rng = random.Random(seed)
    chains_logical = []
    node_id = 0
    for _ in range(K_CHAINS):
        chain = list(range(node_id, node_id + D + 1))
        chains_logical.append(chain)
        node_id += D + 1

    decoys_logical = []
    for chain_idx in range(K_CHAINS):
        for _ in range(DECOYS_PER_CHAIN):
            attach = rng.choice(chains_logical[chain_idx][:-1])
            branch = [attach] + list(range(node_id, node_id + DECOY_LENGTH))
            node_id += DECOY_LENGTH
            decoys_logical.append((chain_idx, attach, branch))

    values = [rng.randint(0, 9) for _ in range(node_id)]
    perm = list(range(node_id))
    rng.shuffle(perm)

    query_chain_idx = 0
    query_chain = [perm[node] for node in chains_logical[query_chain_idx]]
    distractor_chain = [perm[node] for node in chains_logical[1 - query_chain_idx]]

    graph = nx.DiGraph()
    for node in range(node_id):
        graph.add_node(perm[node], value=values[node])

    edge_query = [
        (perm[chains_logical[0][i]], perm[chains_logical[0][i + 1]])
        for i in range(len(chains_logical[0]) - 1)
    ]
    edge_distractor = [
        (perm[chains_logical[1][i]], perm[chains_logical[1][i + 1]])
        for i in range(len(chains_logical[1]) - 1)
    ]
    edge_decoy = []
    for _, _, branch in decoys_logical:
        for i in range(len(branch) - 1):
            edge_decoy.append((perm[branch[i]], perm[branch[i + 1]]))

    pos = {}
    chain0_actual = [perm[node] for node in chains_logical[0]]
    chain1_actual = [perm[node] for node in chains_logical[1]]
    x_step = 2.4
    for i, node in enumerate(chain0_actual):
        pos[node] = (i * x_step, -1.8)
    offset_x = (len(chain0_actual) - len(chain1_actual)) * x_step / 2
    for i, node in enumerate(chain1_actual):
        pos[node] = (i * x_step + offset_x, 1.8)

    by_attach = defaultdict(list)
    for chain_idx, attach_logical, branch in decoys_logical:
        by_attach[(chain_idx, attach_logical)].append(branch)

    for (chain_idx, attach_logical), branches in by_attach.items():
        attach_actual = perm[attach_logical]
        attach_x, attach_y = pos[attach_actual]
        direction = -1 if chain_idx == 0 else 1
        if len(branches) == 1:
            angles = [0.0]
        else:
            angles = [-60 + 120 * i / (len(branches) - 1) for i in range(len(branches))]
        for angle_deg, branch in zip(angles, branches):
            angle_rad = math.radians(angle_deg)
            base_dx = math.sin(angle_rad)
            base_dy = direction * math.cos(angle_rad)
            for step_idx, branch_node_logical in enumerate(branch[1:], start=1):
                branch_node = perm[branch_node_logical]
                radius = 1.7 + (step_idx - 1) * 1.5
                pos[branch_node] = (
                    attach_x + base_dx * radius,
                    attach_y + base_dy * radius,
                )

    return graph, edge_query, edge_distractor, edge_decoy, query_chain, distractor_chain, node_id, pos


def draw_graph(ax, D, seed=42):
    """Draw one panel in the article style."""
    graph, edge_query, edge_distractor, edge_decoy, query_chain, distractor_chain, total_nodes, pos = build_graph(D, seed)
    for u, v in edge_query + edge_distractor + edge_decoy:
        graph.add_edge(u, v)

    node_colors = []
    for node in graph.nodes():
        if node == query_chain[0]:
            node_colors.append('#2ca02c')
        elif node == query_chain[-1]:
            node_colors.append('#1f77b4')
        elif node in query_chain[1:-1]:
            node_colors.append('#ff7f0e')
        elif node in distractor_chain:
            node_colors.append('#ffbb78')
        else:
            node_colors.append('#d9d9d9')

    labels = {node: str(graph.nodes[node]['value']) for node in graph.nodes()}
    node_size = 460

    nx.draw_networkx_edges(
        graph, pos, edgelist=edge_decoy, ax=ax,
        edge_color='#888888', arrows=True, arrowsize=12, width=1.0,
        connectionstyle='arc3,rad=0.12', arrowstyle='-|>', node_size=node_size,
        min_source_margin=8, min_target_margin=10,
    )
    nx.draw_networkx_edges(
        graph, pos, edgelist=edge_distractor, ax=ax,
        edge_color='#ff7f0e', arrows=True, arrowsize=18, width=2.4,
        connectionstyle='arc3,rad=0.08', arrowstyle='-|>', node_size=node_size,
        min_source_margin=8, min_target_margin=10,
    )
    nx.draw_networkx_edges(
        graph, pos, edgelist=edge_query, ax=ax,
        edge_color='#d62728', arrows=True, arrowsize=20, width=3.0,
        connectionstyle='arc3,rad=0.08', arrowstyle='-|>', node_size=node_size,
        min_source_margin=8, min_target_margin=10,
    )

    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color=node_colors, node_size=node_size,
        linewidths=1.2, edgecolors='#222222',
    )
    nx.draw_networkx_labels(
        graph, pos, labels=labels, ax=ax,
        font_size=8, font_color='black', font_weight='bold',
    )

    ax.set_title(f'$D={D},\\; N={total_nodes}$', fontsize=10)
    ax.axis('off')
    xs = [coord[0] for coord in pos.values()]
    ys = [coord[1] for coord in pos.values()]
    pad_x = (max(xs) - min(xs)) * 0.10
    pad_y = (max(ys) - min(ys)) * 0.10
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)


def main():
    fig, axes = plt.subplots(1, len(DEPTHS_TO_PLOT), figsize=(13, 6.5))
    seeds = [42, 11]
    for ax, D, seed in zip(axes, DEPTHS_TO_PLOT, seeds):
        draw_graph(ax, D=D, seed=seed)

    legend_elements = [
        mpatches.Patch(facecolor='#2ca02c', edgecolor='#222', label='Query start $v_0$'),
        mpatches.Patch(facecolor='#1f77b4', edgecolor='#222', label='Query target $v_D$'),
        mpatches.Patch(facecolor='#ff7f0e', edgecolor='#222', label='Query chain (intermediate)'),
        mpatches.Patch(facecolor='#ffbb78', edgecolor='#222', label='Distractor chain'),
        mpatches.Patch(facecolor='#d9d9d9', edgecolor='#222', label='Decoy node'),
        plt.Line2D([0], [0], color='#d62728', linewidth=2.4, label='Query chain edge'),
        plt.Line2D([0], [0], color='#ff7f0e', linewidth=2.0, label='Distractor chain edge'),
        plt.Line2D([0], [0], color='#888888', linewidth=1.0, label='Decoy edge'),
    ]

    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
               fontsize=8, frameon=True, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        'Example graph instances for $D \\in \\{2, 4\\}$ '
        '($K{=}2$ chains, $c{=}4$ decoy branches per chain, branch length $\\ell{=}3$)',
        fontsize=10,
    )
    plt.tight_layout(rect=[0, 0.10, 1, 0.96])
    plt.savefig(OUTPUT_DIR / 'graph_examples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved to {OUTPUT_DIR / 'graph_examples.png'}")


if __name__ == "__main__":
    main()
