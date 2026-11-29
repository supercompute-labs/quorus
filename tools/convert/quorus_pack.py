import re
from pathlib import Path
import torch
from safetensors import safe_open

FP32_SUFFIXES = (
    "branch_mix",
    "anchor_gate.bias",
    "write_gate",
    "pass_gates",
)

LAYER_RE = re.compile(r"(?:model\.)?layers\.(\d+)\.(.+)")


def _remap_quorus_key(raw_key: str) -> str:
    if raw_key.startswith("quorus_loop.mixer."):
        return "quorus.mixer." + raw_key[len("quorus_loop.mixer."):]
    if raw_key.startswith("quorus_loop.entry."):
        return "quorus.entry." + raw_key[len("quorus_loop.entry."):]

    m = LAYER_RE.search(raw_key)
    if m:
        layer_idx, rest = m.group(1), m.group(2)
        return f"quorus.blk.{layer_idx}.{rest}"

    raise ValueError(f"Unrecognized Quorus adapter tensor key: {raw_key}")


def load_quorus_adapter(adapter_path: Path, loop_start: int, loop_end: int, max_passes: int):
    packed = {}
    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        for raw_key in f.keys():
            t = f.get_tensor(raw_key).contiguous()
            bkey = _remap_quorus_key(raw_key)

            if bkey.endswith("write_gate"):
                t = t.reshape(-1)
                assert t.numel() == 4, f"Expected 4 branches for write_gate, got {t.shape}"

            if bkey.endswith("lora_A"):
                assert t.shape[0] == 16 and t.shape[1] % 8 == 0, f"Bad lora_A shape {t.shape}"
            elif bkey.endswith("lora_B"):
                assert t.shape[1] == 16, f"Bad lora_B shape {t.shape}"

            if bkey.endswith(FP32_SUFFIXES):
                arr = t.to(torch.float32).numpy()
                packed[bkey] = ("F32", arr.tobytes(), list(arr.shape))
            else:
                arr = t.to(torch.bfloat16).view(torch.uint16).numpy()
                packed[bkey] = ("BF16", arr.tobytes(), list(t.shape))

    metadata = {
        "quorus.enabled": True,
        "quorus.loop_start": loop_start,
        "quorus.loop_end": loop_end,
        "quorus.max_passes": max_passes,
        "quorus.lora_rank": 16,
        "quorus.lora_alpha": 32.0,
    }
    return packed, metadata


def load_mtp_override(mtp_path: Path) -> dict:
    overrides = {}
    with safe_open(str(mtp_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            t = f.get_tensor(key).contiguous().to(torch.bfloat16)
            arr = t.view(torch.uint16).numpy()
            overrides[key] = ("BF16", arr.tobytes(), list(t.shape))
    return overrides
