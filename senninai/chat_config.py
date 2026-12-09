"""日本語チャットの学習設定。モデル構成は chat_model.make_config を使う。"""

from dataclasses import dataclass


@dataclass
class ChatTrainConfig:
    data_path: str = "data/ja_chat.jsonl"
    tokenizer_path: str = "data/ja_tokenizer.json"
    out_dir: str = "checkpoints/ja_chat"
    preset: str = "small"       # small（約29M）/ base（約91M）
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 5000
    grad_clip: float = 1.0
    eval_every: int = 250
    save_every: int = 500
    eval_fraction: float = 0.02
    seed: int = 42
    device: str = "auto"
