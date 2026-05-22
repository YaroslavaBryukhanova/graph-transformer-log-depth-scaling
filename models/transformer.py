import torch
import torch.nn as nn

"""
Graph Retrieval Transformer — pointer-based architecture.

Architecture:
  - N tokens (one per graph node)
  - Input = value_embed(f(v)) + node_id_embed(v) + query_marker (for start node)
  - Structural pre-processing: 1-hop neighbour aggregation (edge_proj)
  - L Transformer encoder layers (Pre-LN, GELU)
  - Pointer output: dot-product between start-node query and all-node keys
  - IC auxiliary heads: after each layer l, pointer to predict node v_l
"""

class GraphRetrievalTransformer(nn.Module):

    def __init__(self, value_vocab_size: int, max_nodes: int,
                 d_model: int = 128, nhead: int = 8,
                 num_layers: int = 3, dropout: float = 0.0,
                 use_adj_mask: bool = False,
                 use_edge_proj: bool = True):
        super().__init__()
        self.num_layers = num_layers
        self.nhead = nhead
        self.d_model = d_model
        self.use_adj_mask = use_adj_mask
        self.use_edge_proj = use_edge_proj

        # Input embeddings
        self.value_embed   = nn.Embedding(value_vocab_size, d_model)
        self.node_id_embed = nn.Embedding(max_nodes, d_model)
        self.query_marker  = nn.Parameter(torch.zeros(d_model))

        # Structural pre-processing: project neighbour-aggregated features
        self.edge_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        # Transformer layers
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])

        # Pointer heads (dot-product attention instead of Linear -> N)
        self.ptr_query = nn.Linear(d_model, d_model)
        self.ptr_key   = nn.Linear(d_model, d_model)

        # Auxiliary pointer heads for IC (iterative computation)
        self.aux_ptr_queries = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_layers)
        ])
        self.aux_ptr_keys = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_layers)
        ])

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.query_marker, std=0.02)

    def forward(self, node_values, adj_mask, start_nodes):
        """
        Args:
            node_values : (B, N) long
            adj_mask    : (B, N, N) float — additive mask (0 = edge/self, -inf = no edge)
            start_nodes : (B,) long

        Returns:
            logits     : (B, N)
            aux_logits : list[L] of (B, N)
        """
        B, N = node_values.shape
        b_idx = torch.arange(B, device=node_values.device)
        scale = self.d_model ** 0.5

        # Node embeddings: value + unique ID
        node_ids = torch.arange(N, device=node_values.device).unsqueeze(0).expand(B, -1)
        x = self.value_embed(node_values) + self.node_id_embed(node_ids)
        x[b_idx, start_nodes] = x[b_idx, start_nodes] + self.query_marker

        # 1-hop neighbour aggregation via edge_proj
        if self.use_edge_proj:
            adj_binary = (adj_mask == 0).float()
            adj_binary[:, range(N), range(N)] = 0
            degree = adj_binary.sum(dim=-1, keepdim=True).clamp(min=1)
            neighbor_agg = torch.bmm(adj_binary, x) / degree
            x = x + self.edge_proj(neighbor_agg)

        # Attention mask
        if self.use_adj_mask:
            attn_mask = (adj_mask
                         .unsqueeze(1).expand(-1, self.nhead, -1, -1)
                         .reshape(B * self.nhead, N, N))
        else:
            attn_mask = None

        # Transformer layers + auxiliary pointer predictions
        aux_logits = []
        for layer, aux_q, aux_k in zip(self.layers, self.aux_ptr_queries, self.aux_ptr_keys):
            x = layer(x, src_mask=attn_mask)
            start_emb = x[b_idx, start_nodes]
            q = aux_q(start_emb)
            k = aux_k(x)
            aux_logit = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)).squeeze(1) / scale
            aux_logits.append(aux_logit)

        # Final pointer head
        start_emb = x[b_idx, start_nodes]
        q = self.ptr_query(start_emb)
        k = self.ptr_key(x)
        logits = torch.bmm(q.unsqueeze(1), k.transpose(1, 2)).squeeze(1) / scale

        return logits, aux_logits
