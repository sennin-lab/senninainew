"""日本語チャットの推論（ChatLM + KVキャッシュ）。対話履歴を保持して複数ターン会話できる。

  python -m senninai.chat_ja --ckpt checkpoints/ja_base/best_model.pt --tokenizer data/ja_tokenizer.json
"""

import argparse

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .chat_format import IM_END_ID, IM_START_ID, PAD_ID, build_prompt
from .chat_model import ChatLM, ChatLMConfig
from .device import get_device, is_xla


class ChatBot:
    def __init__(self, ckpt_path, tokenizer_path, device="auto", threads=None, quantize=False):
        dev = get_device(device)
        if threads:
            torch.set_num_threads(threads)
        if is_xla(dev):
            # 推論は TPU だと文長ごとに再コンパイルされ遅いので GPU か CPU を使う
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self.tok = Tokenizer.from_file(tokenizer_path)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fields = ChatLMConfig.__dataclass_fields__
        self.config = ChatLMConfig(**{k: v for k, v in ck["config"].items() if k in fields})
        self.model = ChatLM(self.config)
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.to(self.device).eval()
        if quantize and self.device.type == "cpu":
            # CPU 向け: 線形層を int8 に動的量子化（メモリと計算量が約1/4、速度向上）
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.history = []

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=160, temperature=0.7,
                 top_p=0.9, repetition_penalty=1.1):
        ids = list(prompt_ids)
        max_new = min(max_new_tokens, self.config.max_seq_len - len(ids))
        if max_new <= 0:
            return ""
        # プロンプトを一括処理（prefill）し、以降は1トークンずつ KV キャッシュで生成する
        logits, past = self.model.decode(torch.tensor([ids], device=self.device))
        pos, out = len(ids), []
        for _ in range(max_new):
            lg = logits[0, -1].float().clone()
            # 同じ語の繰り返しを抑える（小さなモデルは同じ文を繰り返しがち）
            for t in set(ids[-64:]):
                lg[t] = lg[t] / repetition_penalty if lg[t] > 0 else lg[t] * repetition_penalty
            lg = lg / max(temperature, 1e-5)
            lg[PAD_ID] = float("-inf")
            lg[IM_START_ID] = float("-inf")

            sorted_lg, sorted_idx = torch.sort(lg, descending=True)
            probs = F.softmax(sorted_lg, dim=-1)
            sorted_lg[(probs.cumsum(dim=-1) - probs) > top_p] = float("-inf")  # top-p
            probs = F.softmax(sorted_lg, dim=-1)
            nxt = sorted_idx[torch.multinomial(probs, 1)].item()

            if nxt == IM_END_ID:
                break
            out.append(nxt)
            ids.append(nxt)
            logits, past = self.model.decode(torch.tensor([[nxt]], device=self.device), past, pos)
            pos += 1
        return self.tok.decode(out).strip()

    def reply(self, user_text, max_new_tokens=160, **kw):
        self.history.append({"role": "user", "content": user_text})
        prompt = build_prompt(self.history, self.tok, self.config.max_seq_len, max_new_tokens)
        text = self.generate(prompt, max_new_tokens, **kw)
        self.history.append({"role": "assistant", "content": text})
        return text

    def reset(self):
        self.history = []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/ja_chat/best_model.pt")
    p.add_argument("--tokenizer", default="data/ja_tokenizer.json")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=None, help="CPU のスレッド数（既定: 自動）")
    p.add_argument("--quant", action="store_true", help="CPU で int8 量子化して高速化")
    a = p.parse_args()

    bot = ChatBot(a.ckpt, a.tokenizer, a.device, threads=a.threads, quantize=a.quant)
    print("チャット開始（/reset: 履歴リセット, /quit: 終了）")
    while True:
        try:
            s = input("あなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not s:
            continue
        if s == "/quit":
            break
        if s == "/reset":
            bot.reset()
            continue
        print("AI> " + bot.reply(s))


if __name__ == "__main__":
    main()
