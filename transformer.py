import copy
import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Token Embedding
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, padding_idx: Optional[int] = None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.scale = math.sqrt(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x) * self.scale


# Position Encoding
class PositionEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_len ({self.pe.size(1)})."
            )
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


# Scaled Dot-Product Attention
def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_k = query.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask.bool(), float("-inf"))

    attn_weights = F.softmax(scores, dim=-1)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    return torch.matmul(attn_weights, value), attn_weights

def clones(module: nn.Module, n: int) -> nn.ModuleList:
    """生成 n 个结构相同、参数独立的深拷贝模块列表。"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


# MultiHeadAttention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0, f"d_model ({d_model}) must be divisible by h ({h})"

        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn: Optional[torch.Tensor] = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        nbatches = query.size(0)

        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears[:3], (query, key, value))
        ]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


# Position-wise Feed-Forward Network
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


# Residual Connection + LayerNorm (Post-LN)
class SublayerConnection(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self, x: torch.Tensor, sublayer: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        return self.norm(x + self.dropout(sublayer(x)))


# Encoder Layer
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.sublayers = clones(SublayerConnection(d_model, dropout=dropout), 2)

    def forward(
        self, x: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.sublayers[0](x, lambda t: self.self_attn(t, t, t, mask=src_mask))
        x = self.sublayers[1](x, self.feed_forward)
        return x


# Decoder Layer
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)
        self.sublayers = clones(SublayerConnection(d_model, dropout=dropout), 3)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.sublayers[0](x, lambda t: self.self_attn(t, t, t, mask=tgt_mask))
        x = self.sublayers[1](x, lambda t: self.cross_attn(t, memory, memory, mask=src_mask))
        x = self.sublayers[2](x, self.feed_forward)
        return x


# Encoder Stack
class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        h: int,
        d_ff: int,
        dropout: float = 0.1,
        max_len: int = 5000,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_enc = PositionEncoding(d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, h, d_ff, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.pos_enc(self.tok_emb(src))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


# Decoder Stack
class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_layers: int,
        h: int,
        d_ff: int,
        dropout: float = 0.1,
        max_len: int = 5000,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()
        self.tok_emb = TokenEmbedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_enc = PositionEncoding(d_model, dropout=dropout, max_len=max_len)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, h, d_ff, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.pos_enc(self.tok_emb(tgt))
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


# Full Transformer (default hyperparameters adapted for SCAN)
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int = 17,
        tgt_vocab_size: int = 10,
        src_pad_idx: Optional[int] = 0,
        tgt_pad_idx: Optional[int] = 0,
        d_model: int = 128,
        num_layers: int = 3,
        h: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 128,
        tie_tgt_embeddings: bool = False,
    ):
        super().__init__()
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx
        self.d_model = d_model

        self.encoder = Encoder(
            vocab_size=src_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            h=h,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
            padding_idx=src_pad_idx,
        )
        self.decoder = Decoder(
            vocab_size=tgt_vocab_size,
            d_model=d_model,
            num_layers=num_layers,
            h=h,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
            padding_idx=tgt_pad_idx,
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)

        self._reset_parameters()

        if tie_tgt_embeddings:
            self.generator.weight = self.decoder.tok_emb.embedding.weight

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Embedding) and m.padding_idx is not None:
                    m.weight[m.padding_idx].zero_()

    def make_src_mask(self, src: torch.Tensor) -> Optional[torch.Tensor]:
        if self.src_pad_idx is None:
            return None
        return (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
        seq_len = tgt.size(1)
        causal_mask = (
            torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=tgt.device))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        if self.tgt_pad_idx is None:
            return causal_mask
        pad_mask = (tgt != self.tgt_pad_idx).unsqueeze(1).unsqueeze(2)
        return pad_mask & causal_mask

    def encode(
        self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        return self.encoder(src, src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(tgt)
        dec_out = self.decoder(tgt, memory, src_mask, tgt_mask)
        return self.generator(dec_out)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        memory = self.encode(src, src_mask)
        return self.decode(tgt, memory, src_mask, tgt_mask)










