"""Learned positional embeddings (GPT-2 / BERT style)."""

import torch
import torch.nn as nn


class LearnedPositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(max_seq_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional embeddings to token embeddings.

        Args:
            x: Tensor of shape (batch, seq_len, d_model).

        Returns:
            Tensor of the same shape as ``x``.
        """
        seq_len = x.size(1)
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}"
            )
        positions = torch.arange(seq_len, device=x.device)
        return x + self.embedding(positions)
