"""実行デバイスの選択: TPU(torch_xla) > CUDA > MPS > CPU"""

import torch


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    try:
        import torch_xla.core.xla_model as xm  # Colab の TPU ランタイムに入っている
        return xm.xla_device()
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_xla(device: torch.device) -> bool:
    return device.type == "xla"
