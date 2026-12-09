"""日本語チャットモデルの学習（ChatLM）。高速化・TPU・Drive 再開に対応。

  python -m senninai.train_chat --data data/ja_chat.jsonl --preset base --out checkpoints/ja_base

高速化の内容:
- 動的パディング: 文長に合わせて詰めるため、無駄な計算が大きく減る（GPU/CPU）
- TF32 / bf16（対応GPU）/ fp16 の自動選択、fused AdamW
- --compile で torch.compile（GPU）。長さを 32 の倍数に揃えて再コンパイルを抑える
- TPU は形状固定（再コンパイル防止）、bfloat16
- 生テキスト（{"text": ...}）も混ぜて事前学習できる
"""

import argparse
import contextlib
import json
import math
import os
import random
import time

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tokenizers import Tokenizer

from .chat_format import PAD_ID, encode_conversation, encode_pretrain, to_messages
from .chat_model import ChatLM, make_config
from .device import get_device, is_xla


class ChatDataset(Dataset):
    def __init__(self, path, tokenizer, max_len):
        self.items, skipped = [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                if "text" in ex:
                    chunks = encode_pretrain(ex["text"], tokenizer, max_len)
                    if not chunks:
                        skipped += 1
                    self.items.extend(chunks)
                else:
                    enc = encode_conversation(to_messages(ex), tokenizer, max_len)
                    if enc is None:
                        skipped += 1
                    else:
                        self.items.append(enc)
        print(f"データ読み込み: {len(self.items):,} 件（除外 {skipped:,} 件）")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(max_len, fixed):
    def collate(batch):
        if fixed:
            L = max_len  # TPU: 形状を固定して再コンパイルを防ぐ
        else:
            longest = max(len(x) for x, _ in batch)
            L = min(max_len, ((longest + 31) // 32) * 32)  # 32 の倍数に揃える
        xs = torch.full((len(batch), L), PAD_ID, dtype=torch.long)
        ys = torch.full((len(batch), L), PAD_ID, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            xs[i, :len(x)] = torch.tensor(x, dtype=torch.long)
            ys[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        return xs, ys
    return collate


def get_lr(step, lr, min_lr, warmup, max_steps):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def pick_amp(device):
    """自動混合精度の型を選ぶ。None なら混合精度を使わない。"""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if is_xla(device):
        return torch.bfloat16
    return None


def autocast_for(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast("xla" if is_xla(device) else device.type, dtype=dtype)


def to_device_loader(loader, device):
    if is_xla(device):
        import torch_xla.distributed.parallel_loader as pl
        return pl.MpDeviceLoader(loader, device)
    return loader


@torch.no_grad()
def evaluate(model, loader, device, amp, max_batches=50):
    model.eval()
    total = torch.zeros((), device=device)
    n = 0
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        with autocast_for(device, amp):
            _, loss = model(x, y)
        total += loss.detach()
        n += 1
    model.train()
    return float((total / max(n, 1)).item())


def save_ckpt(path, raw, optimizer, step, best, mc, device):
    state = {
        "arch": "chatlm",
        "step": step,
        "model_state_dict": raw.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_eval": best,
        "config": vars(mc),
    }
    tmp = path + ".tmp"
    if is_xla(device):
        import torch_xla.core.xla_model as xm
        xm.save(state, tmp)
    else:
        torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, raw, optimizer, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    raw.load_state_dict(ck["model_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    for st in optimizer.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                st[k] = v.to(device)
    return ck["step"], ck.get("best_eval", float("inf"))


def train(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = get_device(a.device)
    print(f"Device: {device}")
    if a.threads:
        torch.set_num_threads(a.threads)
    if device.type == "cpu":
        print(f"CPU スレッド数: {torch.get_num_threads()}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    tok = Tokenizer.from_file(a.tokenizer)
    mc = make_config(a.preset, vocab_size=max(8000, tok.get_vocab_size()), max_seq_len=a.max_len)
    ds = ChatDataset(a.data, tok, mc.max_seq_len)
    n_eval = max(1, int(len(ds) * a.eval_fraction))
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed)).tolist()
    collate = make_collate(mc.max_seq_len, fixed=is_xla(device))
    train_loader = DataLoader(Subset(ds, perm[n_eval:]), batch_size=a.batch_size,
                              shuffle=True, drop_last=True, collate_fn=collate, num_workers=a.workers)
    eval_loader = DataLoader(Subset(ds, perm[:n_eval]), batch_size=a.batch_size,
                             shuffle=False, collate_fn=collate)

    raw = ChatLM(mc).to(device)
    print(raw.param_summary())
    model = raw
    if a.compile and device.type == "cuda":
        model = torch.compile(raw)

    amp = pick_amp(device)
    print(f"混合精度: {amp}")
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp == torch.float16))

    decay = [p for p in raw.parameters() if p.dim() >= 2]
    nodecay = [p for p in raw.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": a.weight_decay},
              {"params": nodecay, "weight_decay": 0.0}]
    opt_kw = dict(lr=a.lr, betas=(0.9, 0.95))
    if device.type == "cuda":
        opt_kw["fused"] = True
    optimizer = torch.optim.AdamW(groups, **opt_kw)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": vars(mc), "train": vars(a)}, f, indent=2, ensure_ascii=False)
    last_path = os.path.join(a.out, "last.pt")
    best_path = os.path.join(a.out, "best_model.pt")

    step, best = 0, float("inf")
    if a.resume and os.path.exists(last_path):
        step, best = load_ckpt(last_path, raw, optimizer, device)
        print(f"再開: step {step}")

    if is_xla(device):
        import torch_xla.core.xla_model as xm

    print(f"学習: {a.steps} ステップ / 訓練 {len(perm) - n_eval:,} 件 / 評価 {n_eval:,} 件")
    print(f"{'step':>7} | {'lr':>9} | {'train':>8} | {'eval':>8} | {'tok/s':>9} | {'time':>7}")
    model.train()
    running = torch.zeros((), device=device)
    ntok = torch.zeros((), device=device)
    n_run, t0, t_log, lr = 0, time.time(), time.time(), a.lr

    while step < a.steps:
        for x, y in to_device_loader(train_loader, device):
            if step >= a.steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lr = get_lr(step, a.lr, a.min_lr, a.warmup, a.steps)
            for g in optimizer.param_groups:
                g["lr"] = lr

            with autocast_for(device, amp):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw.parameters(), a.grad_clip)
            if is_xla(device):
                xm.optimizer_step(optimizer)
            else:
                scaler.step(optimizer)
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

            running += loss.detach()
            ntok += (y != PAD_ID).sum()
            n_run += 1
            step += 1

            if step % a.log_every == 0:
                avg = float((running / n_run).item())
                tps = float(ntok.item()) / max(time.time() - t_log, 1e-6)
                print(f"{step:7d} | {lr:9.2e} | {avg:8.4f} | {'':>8} | {tps:9.0f} | {time.time() - t0:6.0f}s", flush=True)
                running.zero_()
                ntok.zero_()
                n_run = 0
                t_log = time.time()

            if step % a.eval_every == 0:
                el = evaluate(model, to_device_loader(eval_loader, device), device, amp)
                print(f"{step:7d} | {'':>9} | {'':>8} | {el:8.4f} | {'':>9} | {time.time() - t0:6.0f}s")
                if el < best:
                    best = el
                    save_ckpt(best_path, raw, optimizer, step, best, mc, device)
                    print(f"        -> best 更新 (eval={el:.4f})")

            if step % a.save_every == 0:
                save_ckpt(last_path, raw, optimizer, step, best, mc, device)

    save_ckpt(last_path, raw, optimizer, step, best, mc, device)
    print(f"完了: {time.time() - t0:.0f}s, best eval={best:.4f}, 保存先 {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ja_chat.jsonl")
    p.add_argument("--tokenizer", default="data/ja_tokenizer.json")
    p.add_argument("--out", default="checkpoints/ja_chat")
    p.add_argument("--preset", default="small", choices=["small", "base"])
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_fraction", type=float, default=0.02)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=None, help="CPU 学習のスレッド数")
    p.add_argument("--compile", action="store_true", help="GPU で torch.compile を使う")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto / cuda / cpu / xla")
    p.add_argument("--no_resume", action="store_true")
    a = p.parse_args()
    a.resume = not a.no_resume
    train(a)


if __name__ == "__main__":
    main()
