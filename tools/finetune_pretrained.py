"""事前学習済みの日本語（または多言語）LLM を、日本語の会話データで微調整する。

GPT 系の大規模モデルをゼロから作るより、既存の事前学習済みモデルを微調整するほうが
少ないデータ・計算量で高い性能が出る。LoRA を使うと GPU メモリも小さくて済む。

  python tools/finetune_pretrained.py --model <HuggingFaceのモデルID> \
      --data data/ja_chat.jsonl --out checkpoints/ft --lora --epochs 2

- 損失は最後の assistant 発話だけで計算する（ユーザー発話は学習しない）
- モデルのチャットテンプレート（apply_chat_template）があればそれを使う
- --merge を付けると LoRA をベースに統合して、単体のモデルとして保存する
"""

import argparse
import json
import os
import random

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def build_example(tok, messages, max_len):
    """最後の assistant 発話だけを学習対象にする。(input_ids, labels) を返す。"""
    prompt_msgs, reply = messages[:-1], messages[-1]["content"]
    if getattr(tok, "chat_template", None):
        prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt_text = "".join(f"{m['role']}: {m['content']}\n" for m in prompt_msgs) + "assistant: "
    prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    reply_ids = tok(reply + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (prompt_ids + reply_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + reply_ids)[:max_len]
    if all(l == -100 for l in labels):
        return None
    return ids, labels


class ChatSFTDataset(Dataset):
    def __init__(self, path, tok, max_len):
        self.items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                if "messages" in ex:
                    msgs = ex["messages"]
                elif "input" in ex and "output" in ex:
                    msgs = [{"role": "user", "content": ex["input"]},
                            {"role": "assistant", "content": ex["output"]}]
                else:
                    continue  # 生テキスト（"text"）は微調整の対象外
                enc = build_example(tok, msgs, max_len)
                if enc:
                    self.items.append(enc)
        print(f"データ: {len(self.items):,} 件")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):
    def collate(batch):
        L = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x)
            labels[i, :len(y)] = torch.tensor(y)
            mask[i, :len(x)] = 1
        return ids, labels, mask
    return collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Hugging Face のモデルID またはローカルのパス")
    p.add_argument("--data", default="data/ja_chat.jsonl")
    p.add_argument("--out", default="checkpoints/ft")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora", action="store_true", help="LoRA で微調整（メモリ節約・高速）")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--merge", action="store_true", help="LoRA を統合して単体モデルとして保存")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"Device: {device}, dtype: {dtype}")

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(device)

    if a.lora:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05,
                         target_modules=a.lora_targets.split(","), task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()

    ds = ChatSFTDataset(a.data, tok, a.max_len)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                        collate_fn=make_collate(tok.pad_token_id))
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = max(1, (len(loader) * a.epochs) // a.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total // 10), total)

    model.train()
    step = 0
    for epoch in range(a.epochs):
        for i, (ids, labels, mask) in enumerate(loader):
            ids, labels, mask = ids.to(device), labels.to(device), mask.to(device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / a.grad_accum).backward()
            if (i + 1) % a.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch} step {step}/{total} loss {out.loss.item():.4f}", flush=True)
        print(f"epoch {epoch} 完了")

    os.makedirs(a.out, exist_ok=True)
    if a.lora and a.merge:
        model = model.merge_and_unload()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"保存しました: {a.out}")


if __name__ == "__main__":
    main()
