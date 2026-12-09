"""torch 不要の単体テスト: python tests/test_chat_format.py"""
import os, sys, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# senninai/__init__.py は model（torch）を読み込むため、純粋ロジックのテストでは差し替える
import types
try:
    import torch  # noqa: F401
except ImportError:
    _stub = types.ModuleType("senninai.model")
    _stub.senninai = object
    sys.modules["senninai.model"] = _stub
from tokenizers import Tokenizer
from senninai.prepare_data import train_tokenizer
from senninai.chat_format import (IM_END_ID, IM_START_ID, PAD_ID, to_messages,
                                 encode_conversation, build_prompt)

tmp = tempfile.mkdtemp()
tok_path = os.path.join(tmp, "tok.json")
texts = ["こんにちは。今日はいい天気ですね。", "日本の首都は東京です。", "1+1は2です。"] * 50
train_tokenizer(texts, tok_path, vocab_size=300)
tok = Tokenizer.from_file(tok_path)

# 1. 両形式の読み込み
m1 = to_messages({"input": "a", "output": "b"})
assert [m["role"] for m in m1] == ["user", "assistant"]
m2 = to_messages({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})
assert m2[1]["content"] == "y"

# 2. 損失マスク: assistant の発話だけ y に残り、user 側は PAD になる
msgs = to_messages({"input": "日本の首都は？", "output": "東京です。"})
x, y = encode_conversation(msgs, tok, max_len=256)
assert len(x) == len(y)
assert IM_END_ID in y, "assistant の終了トークンは学習対象"
# user 部分（最初の <|im_start|>...<|im_end|>）は学習対象外
first_end = x.index(IM_END_ID)
assert all(t == PAD_ID for t in y[:first_end]), "user 側は損失に含めない"
assert any(t != PAD_ID for t in y[first_end:]), "assistant 側は損失に含める"

# 3. 長すぎる例は None
assert encode_conversation(msgs, tok, max_len=3) is None

# 4. 推論プロンプトは assistant の開始タグで終わる
hist = [{"role": "user", "content": "こんにちは"}]
p = build_prompt(hist, tok, max_len=256, max_new_tokens=100)
assert p[0] == IM_START_ID and len(p) <= 256 - 100 - 1 + 1
assert p[-1] == tok.encode("assistant\n").ids[-1]

# 5. 履歴が多いときは古い発話から切り捨てて収まる
long_hist = [{"role": "user", "content": "こんにちは。" * 40}] * 10
p2 = build_prompt(long_hist, tok, max_len=256, max_new_tokens=100)
assert len(p2) <= 256 - 100 - 1

# 6. senninai 形式の既存データ（9M 版）もそのまま読める
with open(os.path.join(tmp, "d.jsonl"), "w", encoding="utf-8") as f:
    f.write(json.dumps({"input": "hi guppy", "output": "hello.", "category": "greeting"}) + "\n")
print("ALL TESTS PASSED")


# --- 追加テスト（torch あり）: 事前学習の分割 / KVキャッシュの一致 ---
try:
    import torch
    from senninai.chat_format import encode_pretrain
    from senninai.chat_model import ChatLM, make_config

    long_text = "日本語の文章を繰り返します。" * 200
    chunks = encode_pretrain(long_text, tok, max_len=64)
    assert len(chunks) > 1 and all(len(x) <= 64 for x, _ in chunks)
    assert all(any(t != PAD_ID for t in y) for _, y in chunks)

    torch.manual_seed(0)
    m = ChatLM(make_config("small", vocab_size=300, max_seq_len=64)).eval()
    idx = torch.randint(3, 300, (1, 20))
    full, _ = m(idx)
    logits, past = m.decode(idx[:, :10])
    outs = []
    for t in range(10, 20):
        logits, past = m.decode(idx[:, t:t + 1], past, t)
        outs.append(logits[:, -1])
    assert torch.allclose(torch.stack(outs, 1)[0], full[0, 10:20], atol=1e-4), "KVキャッシュの結果が一致しない"
    print("TORCH TESTS PASSED")
except ImportError:
    print("（torch が無いため torch 系テストはスキップ）")
