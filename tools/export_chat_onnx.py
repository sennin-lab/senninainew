"""ChatLM を ONNX に書き出し、CPU / ブラウザ向けに int8 量子化する。

  python tools/export_chat_onnx.py --ckpt checkpoints/ja_chat/best_model.pt --out web/model.onnx

- 出力は「最後の位置のロジット」だけ（lm_head を末尾だけに掛けて計算量を削減）
- 入力は input_ids (1, T) で、T は可変。T は 2 以上（プロンプトは必ず複数トークン）
- 書き出し後に PyTorch と ONNX Runtime の結果を照合する
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch
import torch.nn as nn

from senninai.chat_model import ChatLM, ChatLMConfig


class LastLogits(nn.Module):
    """forward の最後の位置だけを返すラッパー（ブラウザ側の生成ループ用）。"""

    def __init__(self, m: ChatLM):
        super().__init__()
        self.m = m

    def forward(self, input_ids):
        m = self.m
        x = m.tok_emb(input_ids)
        for b in m.blocks:
            x, _ = b(x, m.cos, m.sin)
        return m.lm_head(m.norm(x[:, -1:, :]))[:, 0, :]


def load_model(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    fields = ChatLMConfig.__dataclass_fields__
    cfg = ChatLMConfig(**{k: v for k, v in ck["config"].items() if k in fields})
    m = ChatLM(cfg)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval(), cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/ja_chat/best_model.pt")
    p.add_argument("--out", default="web/model.onnx")
    p.add_argument("--tokenizer", default="data/ja_tokenizer.json")
    p.add_argument("--no_quant", action="store_true", help="int8 量子化をしない")
    a = p.parse_args()

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    m, cfg = load_model(a.ckpt)
    wrapper = LastLogits(m).eval()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fp32_path = a.out.replace(".onnx", "_fp32.onnx")

    dummy = torch.randint(3, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (dummy,), fp32_path,
            input_names=["input_ids"], output_names=["logits"],
            dynamic_axes={"input_ids": {1: "seq"}},
            opset_version=17, dynamo=False,
        )
    print(f"fp32 書き出し: {fp32_path} ({os.path.getsize(fp32_path) / 1e6:.1f} MB)")

    final = fp32_path
    if not a.no_quant:
        quantize_dynamic(fp32_path, a.out, weight_type=QuantType.QInt8, per_channel=True)
        final = a.out
        print(f"int8 量子化: {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
    else:
        os.replace(fp32_path, a.out)
        final = a.out

    # 検証: PyTorch と ONNX Runtime の出力を比較
    sess = ort.InferenceSession(final, providers=["CPUExecutionProvider"])
    agree = 0
    for T in (2, 17, 60):
        ids = torch.randint(3, cfg.vocab_size, (1, T))
        with torch.no_grad():
            ref = wrapper(ids).numpy()
        got = sess.run(None, {"input_ids": ids.numpy()})[0]
        top_ref, top_got = int(ref.argmax()), int(got.argmax())
        agree += int(top_ref == top_got)
        print(f"T={T:3d}: 最大誤差 {np.abs(ref - got).max():.4f}, 最大候補 一致={top_ref == top_got}")
    print(f"検証: {agree}/3 で最大候補が一致")

    # ブラウザ用の付属ファイル（設定とトークナイザ）
    import json, shutil
    out_dir = os.path.dirname(a.out) or "."
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_size": cfg.vocab_size, "max_seq_len": cfg.max_seq_len}, f)
    if os.path.exists(a.tokenizer):
        shutil.copy(a.tokenizer, os.path.join(out_dir, "tokenizer.json"))
    print(f"付属ファイルを {out_dir} に書き出しました")
    if fp32_path != final and os.path.exists(fp32_path):
        os.remove(fp32_path)


if __name__ == "__main__":
    main()
