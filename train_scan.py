"""
使用手写 Transformer 在 SCAN (simple split) 数据集上进行训练与评估。

用法（在工作区根目录 d:\\具身智能 下执行）：
    .venv\\Scripts\\python.exe transformer\\train_scan.py
"""

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

# 兼容作为脚本直接运行或作为包导入
THIS_DIR = Path(__file__).resolve().parent
try:
    from .transformer import Transformer
except ImportError:
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    from transformer import Transformer  # noqa: E402


PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


class Vocab:
    def __init__(self, tokens: List[str]):
        specials = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        unique_tokens = sorted(set(tokens))
        self.itos: List[str] = specials + [t for t in unique_tokens if t not in specials]
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: List[str], add_bos_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(tok, UNK_IDX) for tok in tokens]
        if add_bos_eos:
            return [BOS_IDX] + ids + [EOS_IDX]
        return ids

    def decode(self, ids: List[int], stop_at_eos: bool = True) -> List[str]:
        out: List[str] = []
        for idx in ids:
            if idx == BOS_IDX or idx == PAD_IDX:
                continue
            if stop_at_eos and idx == EOS_IDX:
                break
            out.append(self.itos[idx])
        return out


def load_scan_file(path: Path) -> List[Tuple[List[str], List[str]]]:
    pairs: List[Tuple[List[str], List[str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            src_part, tgt_part = line.split(" OUT: ")
            src_tokens = src_part.removeprefix("IN: ").strip().split()
            tgt_tokens = tgt_part.strip().split()
            pairs.append((src_tokens, tgt_tokens))
    return pairs


class ScanDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[List[str], List[str]]],
        src_vocab: Vocab,
        tgt_vocab: Vocab,
    ):
        self.samples: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.tensor(src_vocab.encode(src, add_bos_eos=False), dtype=torch.long),
                torch.tensor(tgt_vocab.encode(tgt, add_bos_eos=True), dtype=torch.long),
            )
            for src, tgt in pairs
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    src_list, tgt_list = zip(*batch)
    src_batch = pad_sequence(src_list, batch_first=True, padding_value=PAD_IDX)
    tgt_batch = pad_sequence(tgt_list, batch_first=True, padding_value=PAD_IDX)
    return src_batch, tgt_batch


class NoamLRScheduler(torch.optim.lr_scheduler.LambdaLR):
    """原论文 Section 5.3 的 Warmup + 逆平方根衰减调度器。"""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 800,
        factor: float = 0.5,
    ):
        def lr_lambda(step: int) -> float:
            step = max(step, 1)
            return factor * (d_model**-0.5) * min(step**-0.5, step * (warmup_steps**-1.5))

        super().__init__(optimizer, lr_lambda)


@torch.no_grad()
def greedy_decode_batch(
    model: Transformer,
    src: torch.Tensor,
    max_len: int = 64,
) -> torch.Tensor:
    model.eval()
    batch_size = src.size(0)
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)

    ys = torch.full((batch_size, 1), BOS_IDX, dtype=torch.long, device=src.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)

    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask=src_mask)
        next_tok = logits[:, -1, :].argmax(dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, PAD_IDX), next_tok)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished = finished | (next_tok == EOS_IDX)
        if finished.all():
            break

    return ys


def train_one_epoch(
    model: Transformer,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: NoamLRScheduler,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_tokens = 0

    for src, tgt in loader:
        src = src.to(device)
        tgt = tgt.to(device)

        # Teacher Forcing: 输入去掉最后一个 token，标签去掉开头的 <bos>
        tgt_in = tgt[:, :-1]
        tgt_gold = tgt[:, 1:]

        optimizer.zero_grad()
        logits = model(src, tgt_in)  # (B, L_tgt - 1, tgt_vocab_size)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_gold.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        non_pad = (tgt_gold != PAD_IDX).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate(
    model: Transformer,
    loader: DataLoader,
    tgt_vocab: Vocab,
    device: torch.device,
    max_gen_len: int = 64,
) -> Tuple[float, float]:
    model.eval()
    exact_matches = 0
    total_samples = 0
    correct_tokens = 0
    total_tokens = 0

    for src, tgt in loader:
        src = src.to(device)
        preds = greedy_decode_batch(model, src, max_len=max_gen_len).cpu().tolist()
        golds = tgt.tolist()

        for pred_ids, gold_ids in zip(preds, golds):
            pred_toks = tgt_vocab.decode(pred_ids, stop_at_eos=True)
            gold_toks = tgt_vocab.decode(gold_ids, stop_at_eos=True)
            if pred_toks == gold_toks:
                exact_matches += 1
            total_samples += 1

            for p, g in zip(pred_toks, gold_toks):
                if p == g:
                    correct_tokens += 1
            total_tokens += len(gold_toks)

    exact_acc = exact_matches / max(total_samples, 1)
    token_acc = correct_tokens / max(total_tokens, 1)
    return exact_acc, token_acc


def resolve_data_files(data_dir: Path) -> Tuple[Path, Path]:
    search_roots = [data_dir, THIS_DIR / "data" / "SCAN", THIS_DIR.parent / "data" / "SCAN"]
    for root in search_roots:
        for sub in (root, root / "simple_split"):
            train_p = sub / "tasks_train_simple.txt"
            test_p = sub / "tasks_test_simple.txt"
            if train_p.exists() and test_p.exists():
                return train_p, test_p
    raise FileNotFoundError(
        f"未找到 SCAN 数据文件 tasks_train_simple.txt / tasks_test_simple.txt（已检查 {data_dir} 及默认 data/SCAN 目录）"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Transformer on SCAN (simple split)")
    parser.add_argument("--data_dir", type=str, default=str(THIS_DIR / "data" / "SCAN"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--warmup_steps", type=int, default=800)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default=str(THIS_DIR / "scan_transformer.pt"))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_path, test_path = resolve_data_files(Path(args.data_dir))

    train_pairs = load_scan_file(train_path)
    test_pairs = load_scan_file(test_path)

    src_vocab = Vocab([tok for src, _ in train_pairs for tok in src])
    tgt_vocab = Vocab([tok for _, tgt in train_pairs for tok in tgt])

    max_src_len = max(len(s) for s, _ in train_pairs + test_pairs)
    max_tgt_len = max(len(t) for _, t in train_pairs + test_pairs)

    print(f"Device: {device}")
    print(
        f"SCAN simple split | train: {len(train_pairs):,}, test: {len(test_pairs):,} | "
        f"src_vocab: {len(src_vocab)}, tgt_vocab: {len(tgt_vocab)} | "
        f"max_src_len: {max_src_len}, max_tgt_len: {max_tgt_len}"
    )

    train_loader = DataLoader(
        ScanDataset(train_pairs, src_vocab, tgt_vocab),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        ScanDataset(test_pairs, src_vocab, tgt_vocab),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        src_pad_idx=PAD_IDX,
        tgt_pad_idx=PAD_IDX,
        d_model=args.d_model,
        num_layers=args.num_layers,
        h=args.heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=args.max_len,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model params: {num_params:,} "
        f"(d_model={args.d_model}, layers={args.num_layers}, h={args.heads}, d_ff={args.d_ff})"
    )

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamLRScheduler(
        optimizer,
        d_model=args.d_model,
        warmup_steps=args.warmup_steps,
        factor=args.lr_factor,
    )

    best_exact = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        exact_acc, token_acc = evaluate(
            model, test_loader, tgt_vocab, device, max_gen_len=max_tgt_len + 4
        )
        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"loss: {train_loss:.4f} | "
            f"test_exact: {exact_acc * 100:6.2f}% | "
            f"test_tok: {token_acc * 100:6.2f}% | "
            f"lr: {cur_lr:.6f} | {dt:.1f}s"
        )

        if exact_acc >= best_exact:
            best_exact = exact_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "src_itos": src_vocab.itos,
                    "tgt_itos": tgt_vocab.itos,
                    "config": vars(args),
                    "best_exact_acc": best_exact,
                },
                args.save_path,
            )

    print(f"\nBest Test Exact Match: {best_exact * 100:.2f}% (saved to {args.save_path})")

    # 抽样展示 5 条测试集预测对比
    print("\n--- Sample Predictions ---")
    samples = random.sample(test_pairs, k=5)
    for src_toks, gold_toks in samples:
        src_tensor = torch.tensor(
            [src_vocab.encode(src_toks)], dtype=torch.long, device=device
        )
        pred_ids = greedy_decode_batch(model, src_tensor, max_len=max_tgt_len + 4)[0].cpu().tolist()
        pred_toks = tgt_vocab.decode(pred_ids, stop_at_eos=True)
        status = "OK" if pred_toks == gold_toks else "DIFF"
        print(f"[{status}] IN : {' '.join(src_toks)}")
        print(f"     GOLD: {' '.join(gold_toks)}")
        print(f"     PRED: {' '.join(pred_toks)}")


if __name__ == "__main__":
    main()
