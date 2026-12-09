"""日本語チャット用のモデル（ChatLM）。senninai より現代的な構成。

- RoPE（回転位置埋め込み）  … 学習データより長い文への汎化が良い
- RMSNorm / SwiGLU           … 同じ規模で品質が上がりやすい
- SDPA（scaled_dot_product_attention）… PyTorch の高速な注意機構を使用
- KV キャッシュ              … 推論で1トークンずつ高速に生成
- 重みの共有（埋め込み ⇔ 出力）

プリセット: "small" 約29M / "base" 約91M
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChatLMConfig:
    vocab_size: int = 8000
    max_seq_len: int = 256
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 1376
    dropout: float = 0.0
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2


PRESETS = {
    "small": dict(d_model=512, n_layers=8, n_heads=8, ffn_hidden=1376),
    "base": dict(d_model=768, n_layers=12, n_heads=12, ffn_hidden=2048),
}


def make_config(preset="small", **overrides) -> ChatLMConfig:
    kw = dict(PRESETS[preset])
    kw.update(overrides)
    return ChatLMConfig(**kw)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        x = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.type_as(self.weight) * self.weight


def rope_cache(max_len, head_dim, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin, pos):
    """x: (B, H, T, hd)。位置 pos から始まる T 個分の回転を掛ける。"""
    T = x.size(2)
    cos = cos[pos:pos + T][None, None]
    sin = sin[pos:pos + T][None, None]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).type_as(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.n_heads
        self.hd = c.d_model // c.n_heads
        self.dropout = c.dropout
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.out = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x, cos, sin, past=None, pos=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, cos, sin, pos)
        k = apply_rope(k, cos, sin, pos)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        # 学習・全文の一括処理は因果マスク、1トークン生成（キャッシュあり）はマスク不要
        causal = past is None and bool(T > 1)  # ONNX 書き出し時もこの値で固定される（T>=2 を前提）
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.up = nn.Linear(c.d_model, c.ffn_hidden, bias=False)
        self.down = nn.Linear(c.ffn_hidden, c.d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = RMSNorm(c.d_model)
        self.attn = Attention(c)
        self.norm2 = RMSNorm(c.d_model)
        self.ffn = SwiGLU(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin, past=None, pos=0):
        a, kv = self.attn(self.norm1(x), cos, sin, past, pos)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, kv


class ChatLM(nn.Module):
    def __init__(self, c: ChatLMConfig):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # 重み共有
        cos, sin = rope_cache(c.max_seq_len, c.d_model // c.n_heads)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        # 残差に足す層は深さに応じて小さく初期化（学習を安定させる）
        for b in self.blocks:
            nn.init.normal_(b.attn.out.weight, std=0.02 / math.sqrt(2 * c.n_layers))
            nn.init.normal_(b.ffn.down.weight, std=0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        """学習用: (logits, loss)。targets の 0 は損失から除外される。"""
        x = self.drop(self.tok_emb(idx))
        for b in self.blocks:
            x, _ = b(x, self.cos, self.sin)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=self.config.pad_id,
            )
        return logits, loss

    @torch.no_grad()
    def decode(self, idx, past=None, pos=0):
        """KV キャッシュを使う推論用。戻り値は (logits, 新しいキャッシュ)。"""
        x = self.tok_emb(idx)
        new_past = []
        for i, b in enumerate(self.blocks):
            x, kv = b(x, self.cos, self.sin, None if past is None else past[i], pos)
            new_past.append(kv)
        return self.lm_head(self.norm(x)), new_past

    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def param_summary(self):
        n = self.param_count()
        return f"ChatLM: {n:,} params ({n / 1e6:.1f}M)"
