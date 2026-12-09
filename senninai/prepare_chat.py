"""学習データから日本語用 BPE トークナイザを作る。

  python -m senninai.prepare_chat --data data/ja_chat.jsonl --tokenizer data/ja_tokenizer.json
"""

import argparse
import json

from .chat_format import to_messages
from .prepare_data import train_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ja_chat.jsonl")
    p.add_argument("--tokenizer", default="data/ja_tokenizer.json")
    p.add_argument("--vocab_size", type=int, default=8000)
    a = p.parse_args()

    texts = []
    with open(a.data, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                texts += [m["content"] for m in to_messages(json.loads(line))]
    print(f"テキスト {len(texts):,} 件からトークナイザを作成します")
    train_tokenizer(texts, a.tokenizer, vocab_size=a.vocab_size)


if __name__ == "__main__":
    main()
