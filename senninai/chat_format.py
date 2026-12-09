"""チャット形式の整形と学習マスク。torch に依存しない純粋 Python。

学習データ1行の形式（どちらでも可）:
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  {"input": "...", "output": "..."}          ← senninai 形式もそのまま読める

損失は assistant の発話（<|im_end|> を含む）だけで計算し、user 側は無視する。
"""

from typing import List, Optional, Tuple

IM_START_ID = 1  # <|im_start|>
IM_END_ID = 2    # <|im_end|>
PAD_ID = 0       # <pad>
ROLES = ("system", "user", "assistant")


def to_messages(example: dict) -> list:
    if "text" in example:  # 事前学習用の生テキスト（長文は encode_pretrain で分割する）
        return [{"role": "assistant", "content": example["text"]}]
    if "messages" in example:
        msgs = example["messages"]
    elif "input" in example and "output" in example:
        msgs = [
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": example["output"]},
        ]
    else:
        raise ValueError("例は 'messages' または 'input'/'output' を持つ必要があります")
    for m in msgs:
        if m.get("role") not in ROLES:
            raise ValueError(f"不明な role です: {m.get('role')}")
    return msgs


def encode_message(role: str, content: str, tokenizer) -> Tuple[List[int], List[int]]:
    """1発話を (ids, weights) にする。weight=1 は学習対象（assistant）。"""
    head = [IM_START_ID] + tokenizer.encode(f"{role}\n").ids
    body = tokenizer.encode(content.strip()).ids + [IM_END_ID]
    w = 1 if role == "assistant" else 0
    return head + body, [0] * len(head) + [w] * len(body)


def encode_conversation(messages: list, tokenizer, max_len: int) -> Optional[Tuple[List[int], List[int]]]:
    """学習用の (x, y) を返す。長すぎる・学習対象がない例は None。

    y のうち学習対象でない位置は PAD_ID にする（モデル側で ignore_index=0）。
    """
    ids, weights = [], []
    for m in messages:
        i, w = encode_message(m["role"], m["content"], tokenizer)
        ids += i
        weights += w
    if len(ids) < 3 or len(ids) > max_len + 1:
        return None
    x = ids[:-1]
    y = [t if w else PAD_ID for t, w in zip(ids[1:], weights[1:])]
    if all(t == PAD_ID for t in y):
        return None
    return x, y


def build_prompt(messages: list, tokenizer, max_len: int, max_new_tokens: int) -> List[int]:
    """推論用プロンプト。末尾に assistant の開始タグを付け、古い発話から切り捨てて収める。"""
    budget = max_len - max_new_tokens - 1
    start = [IM_START_ID] + tokenizer.encode("assistant\n").ids
    turns = [encode_message(m["role"], m["content"], tokenizer)[0] for m in messages]
    while turns and sum(len(t) for t in turns) + len(start) > budget:
        turns.pop(0)
    return [t for turn in turns for t in turn] + start


def encode_pretrain(text: str, tokenizer, max_len: int) -> List[Tuple[List[int], List[int]]]:
    """生テキストを max_len ごとに分割し、(x, y) のリストを返す。

    全文を assistant の発話として扱い、文章そのものを学習させる（事前学習）。
    バイト単位で切ると文字が壊れるため、トークン単位で分割する。
    """
    head = [IM_START_ID] + tokenizer.encode("assistant\n").ids
    body = tokenizer.encode(text.strip()).ids
    chunk = max_len - len(head) - 1  # 末尾の <|im_end|> 分を確保
    out = []
    for s in range(0, len(body), chunk):
        piece = body[s:s + chunk] + [IM_END_ID]
        if len(piece) < 4:
            continue
        ids = head + piece
        w = [0] * len(head) + [1] * len(piece)
        x = ids[:-1]
        y = [t if wt else PAD_ID for t, wt in zip(ids[1:], w[1:])]
        out.append((x, y))
    return out
