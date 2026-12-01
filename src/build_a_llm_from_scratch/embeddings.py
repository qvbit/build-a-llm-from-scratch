"""Embeddings: token IDs -> vectors.

nn.Embedding(vocab_size, emb_dim) is a trainable lookup table: row i is the
vector for token ID i. It gives the same result as one_hot(id) @ W.

The same token gets the same vector wherever it appears, and self-attention
ignores order. So we add a positional embedding as well. GPT learns one
vector per position (an absolute positional embedding).
"""

import torch
from torch import nn


class GPTEmbedding(nn.Module):
    """(batch, seq_len) token IDs -> (batch, seq_len, emb_dim) input embeddings."""

    def __init__(self, vocab_size: int, emb_dim: int, context_length: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        return self.tok_emb(ids) + self.pos_emb(positions)  # (T, D) broadcasts over batch
