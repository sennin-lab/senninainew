"""公開の日本語データセットを、senninai の学習形式（messages の JSONL）に変換する。

既定のデータセット: izumi-lab/llm-japanese-dataset-vanilla
  - 列: instruction / input / output（指示応答形式）
  - ライセンス: CC-BY-SA 4.0（出典表示と、同じ条件での共有が必要）
  - 約250万件。全件は重いので、ストリーミングで必要な件数だけ読む

使い方（Hugging Face から直接）:
  pip install datasets
  python tools/import_public_ja.py --max_samples 100000 --out data/ja_public.jsonl

使い方（ダウンロード済みの JSONL から）:
  python tools/import_public_ja.py --local data-cc-by-sa.jsonl --max_samples 100000

出力と同時に data/SOURCES_ja_public.md（出典・ライセンス・件数）を書き出す。
"""

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import date

DATASET = "izumi-lab/llm-japanese-dataset-vanilla"
LICENSE = "CC-BY-SA 4.0"


def to_example(row):
    """1行を {"messages": [...]} に変換する。条件を満たさなければ None。"""
    instr = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or "").strip()
    if not instr or not out:
        return None
    user = instr if not inp else f"{instr}\n{inp}"
    return {"messages": [
        {"role": "user", "content": user},
        {"role": "assistant", "content": out},
    ]}


def passes_filter(ex, min_out, max_out, max_user):
    u = ex["messages"][0]["content"]
    a = ex["messages"][1]["content"]
    if len(a) < min_out or len(a) > max_out or len(u) > max_user:
        return False
    # 同じ文字の連続など、明らかに壊れた出力を除く
    if len(set(a)) < 4:
        return False
    return True


def iter_rows(args):
    if args.local:
        with open(args.local, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("datasets が必要です: pip install datasets")
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    # シャッフルバッファで偏りを減らす（ストリーミングでも全体から混ぜられる）
    ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    yield from ds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=DATASET)
    p.add_argument("--split", default="train")
    p.add_argument("--local", default=None, help="ダウンロード済みの JSONL を使う場合")
    p.add_argument("--out", default="data/ja_public.jsonl")
    p.add_argument("--max_samples", type=int, default=100000)
    p.add_argument("--min_out", type=int, default=2, help="応答の最小文字数")
    p.add_argument("--max_out", type=int, default=800, help="応答の最大文字数（長文は学習時間の無駄）")
    p.add_argument("--max_user", type=int, default=600, help="指示・入力の最大文字数")
    p.add_argument("--shuffle_buffer", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    random.seed(a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    seen = set()
    kept = dropped = dup = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for row in iter_rows(a):
            if kept >= a.max_samples:
                break
            ex = to_example(row)
            if ex is None or not passes_filter(ex, a.min_out, a.max_out, a.max_user):
                dropped += 1
                continue
            key = hashlib.md5((ex["messages"][0]["content"] + "\x00" + ex["messages"][1]["content"]).encode("utf-8")).hexdigest()
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 10000 == 0:
                print(f"  {kept:,} 件", flush=True)

    src = a.local or a.dataset
    with open(os.path.join(os.path.dirname(a.out) or ".", "SOURCES_ja_public.md"), "w", encoding="utf-8") as f:
        f.write(f"# 学習データの出典\n\n"
                f"- データセット: {src}\n- ライセンス: {LICENSE}\n"
                f"- 取得日: {date.today().isoformat()}\n- 採用件数: {kept:,}\n\n"
                f"## 利用条件\n\n- 出典（データセット名）を表示してください。\n"
                f"- 派生データ（変換したデータ）も同じ CC-BY-SA 4.0 の条件で公開する必要があります。\n"
                f"- 学習したモデルを公開・商用利用する場合は、ライセンス条件を確認してください。\n")
    print(f"完了: 採用 {kept:,} 件 / 除外 {dropped:,} 件 / 重複 {dup:,} 件 → {a.out}")


if __name__ == "__main__":
    main()
