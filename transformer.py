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


# Full Transformer
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_idx: Optional[int] = None,
        tgt_pad_idx: Optional[int] = None,
        d_model: int = 512,
        num_layers: int = 6,
        h: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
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


# Noam Learning Rate Scheduler (Section 5.3, Eq. 3)
class NoamLRScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        factor: float = 1.0,
    ):
        def lr_lambda(step: int) -> float:
            step = max(step, 1)
            return factor * (d_model**-0.5) * min(step**-0.5, step * (warmup_steps**-1.5))

        super().__init__(optimizer, lr_lambda)


def _run_self_tests() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running self-tests on {device}...")

    # Test 1: Base-scale forward shape, parameter count, and padding_idx zero-init
    base_model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        src_pad_idx=0,
        tgt_pad_idx=0,
        d_model=512,
        num_layers=6,
        h=8,
        d_ff=2048,
        dropout=0.1,
    ).to(device)
    assert torch.all(base_model.encoder.tok_emb.embedding.weight[0] == 0)
    assert torch.all(base_model.decoder.tok_emb.embedding.weight[0] == 0)
    src = torch.randint(1, 1000, (2, 16), device=device)
    tgt = torch.randint(1, 1000, (2, 20), device=device)
    out = base_model(src, tgt)
    assert out.shape == (2, 20, 1000), f"Unexpected shape: {out.shape}"
    num_params = sum(p.numel() for p in base_model.parameters())
    print(f"[PASS] Test 1 - Base forward shape: {tuple(out.shape)}, params: {num_params:,}")

    # Test 2: Causal mask gradient check (no future token leakage)
    small_model = Transformer(
        src_vocab_size=20,
        tgt_vocab_size=15,
        src_pad_idx=0,
        tgt_pad_idx=0,
        d_model=64,
        num_layers=2,
        h=4,
        d_ff=128,
        dropout=0.0,
    ).to(device)
    small_model.eval()

    src_s = torch.tensor([[2, 5, 7, 3, 0, 0]], device=device)
    tgt_s = torch.tensor([[2, 4, 6, 8, 5, 3]], device=device)
    src_mask = small_model.make_src_mask(src_s)
    tgt_mask = small_model.make_tgt_mask(tgt_s)

    memory = small_model.encode(src_s, src_mask)
    tgt_emb = small_model.decoder.tok_emb(tgt_s).detach().requires_grad_(True)
    x = small_model.decoder.pos_enc(tgt_emb)
    for layer in small_model.decoder.layers:
        x = layer(x, memory, src_mask, tgt_mask)
    logits = small_model.generator(x)

    check_pos = 2
    logits[0, check_pos].sum().backward()
    future_grad = tgt_emb.grad[0, check_pos + 1 :].abs().max().item()
    past_grad = tgt_emb.grad[0, : check_pos + 1].abs().max().item()
    assert future_grad == 0.0, f"Causal mask leaked! future_grad={future_grad}"
    assert past_grad > 0.0, "Past positions should receive non-zero gradient!"
    print(
        f"[PASS] Test 2 - Causal mask verified (future_grad={future_grad}, past_grad={past_grad:.4f})"
    )

    # Test 3: Padding mask invariance
    src_no_pad = torch.tensor([[2, 5, 7, 3]], device=device)
    src_with_pad = torch.tensor([[2, 5, 7, 3, 0, 0, 0]], device=device)
    with torch.no_grad():
        enc_no_pad = small_model.encode(src_no_pad)
        enc_with_pad = small_model.encode(src_with_pad)[:, :4, :]
    assert torch.allclose(enc_no_pad, enc_with_pad, atol=1e-5), "Padding affected real tokens!"
    print("[PASS] Test 3 - Padding mask invariance verified")

    # Test 4: Autoregressive greedy decoding smoke test
    bos_idx, max_gen = 2, 10
    with torch.no_grad():
        mem = small_model.encode(src_with_pad)
        s_mask = small_model.make_src_mask(src_with_pad)
        ys = torch.full((1, 1), bos_idx, dtype=torch.long, device=device)
        for _ in range(max_gen - 1):
            step_logits = small_model.decode(ys, mem, src_mask=s_mask)
            next_tok = step_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_tok], dim=1)
    assert ys.shape == (1, max_gen)
    print(f"[PASS] Test 4 - Greedy decode smoke test: {ys.tolist()}")

    # Test 5: NoamLR warmup & decay trend
    opt = torch.optim.Adam(small_model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = NoamLRScheduler(opt, d_model=64, warmup_steps=10)
    lrs = []
    for _ in range(20):
        opt.step()
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    assert lrs[0] < lrs[9] and lrs[9] > lrs[19], f"Unexpected NoamLR curve: {lrs}"
    print(f"[PASS] Test 5 - NoamLR curve verified (step1={lrs[0]:.5f}, peak={lrs[9]:.5f}, step20={lrs[19]:.5f})")


if __name__ == "__main__":
    _run_self_tests()









