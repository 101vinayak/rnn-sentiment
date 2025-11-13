#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from typing import Optional


def get_activation(name: Optional[str]) -> nn.Module:
    """
    Activation applied to the final feature before the output layer.
    Allowed: 'sigmoid', 'relu', 'tanh', None
    """
    if name is None:
        return nn.Identity()
    name = name.lower()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class _BaseSequenceClassifier(nn.Module):
    """
    Common scaffold:
      - Embedding(dim=embed_dim)
      - Encoder (defined by subclass)
      - Optional projection activation (sigmoid/relu/tanh/none)
      - Dropout
      - Linear -> sigmoid (binary)
    Notes:
      * RNN/LSTM internal nonlinearity is Tanh; here we expose a *project*
        activation to match the assignment's 'Activation Function' variation.
      * Two hidden recurrent layers are controlled via `num_layers=2`.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        proj_activation: Optional[str] = "relu",
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.proj_act = get_activation(proj_activation)

        # subclasses must set:
        #   self.encoder
        #   self.feat_dim (dimension of the final feature)
        # and implement _encode(x) -> feature[B, feat_dim]

        self.out = nn.Sequential(
            nn.Linear(0, 0)  # placeholder; will reset in subclass once feat_dim known
        )

    def _post_init_output(self):
        # Replace placeholder with actual output head
        self.out = nn.Sequential(
            nn.Linear(self.feat_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: LongTensor [B, T]
        returns: logits in [0,1], shape [B, 1]
        """
        feat = self._encode(x)                 # [B, feat_dim]
        feat = self.proj_act(feat)             # apply chosen activation
        feat = self.dropout(feat)
        return self.out(feat)                   # [B, 1]


class RNNClassifier(_BaseSequenceClassifier):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        proj_activation: Optional[str] = "relu",
    ):
        super().__init__(vocab_size, embed_dim, hidden_size, num_layers, dropout, proj_activation)
        self.encoder = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.feat_dim = hidden_size
        self._post_init_output()

    def _encode(self, x):
        emb = self.embed(x)            # [B, T, E]
        out, h_n = self.encoder(emb)   # h_n: [num_layers, B, H]
        last = h_n[-1]                 # top layer last state: [B, H]
        return last


class LSTMClassifier(_BaseSequenceClassifier):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        proj_activation: Optional[str] = "relu",
    ):
        super().__init__(vocab_size, embed_dim, hidden_size, num_layers, dropout, proj_activation)
        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.feat_dim = hidden_size
        self._post_init_output()

    def _encode(self, x):
        emb = self.embed(x)             # [B, T, E]
        out, (h_n, c_n) = self.encoder(emb)
        last = h_n[-1]                  # [B, H]
        return last


class BiLSTMClassifier(_BaseSequenceClassifier):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.5,
        proj_activation: Optional[str] = "relu",
    ):
        super().__init__(vocab_size, embed_dim, hidden_size, num_layers, dropout, proj_activation)
        self.encoder = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.feat_dim = hidden_size * 2
        self._post_init_output()

    def _encode(self, x):
        emb = self.embed(x)                 # [B, T, E]
        out, (h_n, c_n) = self.encoder(emb) # h_n: [num_layers*2, B, H]
        # Concatenate last-layer forward & backward states
        # For bidirectional LSTM, last layer forward index = -2, backward index = -1
        fwd = h_n[-2]                       # [B, H]
        bwd = h_n[-1]                       # [B, H]
        feat = torch.cat([fwd, bwd], dim=-1)  # [B, 2H]
        return feat


def build_model(
    architecture: str,
    vocab_size: int,
    embed_dim: int = 100,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.5,
    activation: Optional[str] = "relu",
) -> nn.Module:
    """
    Factory for models.
      architecture: 'rnn' | 'lstm' | 'bilstm'
      activation: 'sigmoid' | 'relu' | 'tanh' | None
    """
    architecture = architecture.lower()
    if architecture == "rnn":
        return RNNClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation)
    if architecture == "lstm":
        return LSTMClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation)
    if architecture == "bilstm":
        return BiLSTMClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation)
    raise ValueError(f"Unknown architecture: {architecture}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # quick smoke test
    vocab = 10000
    x = torch.randint(0, vocab, (8, 50))  # batch=8, seq=50

    for arch in ["rnn", "lstm", "bilstm"]:
        m = build_model(arch, vocab_size=vocab, embed_dim=100, hidden_size=64, num_layers=2, dropout=0.5, activation="relu")
        y = m(x)
        print(arch, y.shape, "trainable params:", count_parameters(m))

