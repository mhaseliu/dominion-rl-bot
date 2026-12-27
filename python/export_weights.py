"""Export a trained DominionTransformer PyTorch checkpoint to the flat DOMRL001 binary format for pure-Rust inference."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from python.model import ModelConfig

MAGIC = b"DOMRL001"
DTYPE_F32 = 0


def export_checkpoint(ckpt_path: str | Path, out_path: str | Path, weights: str = "ema") -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(payload["model_config"])
    if cfg.arch != "sdpa":
        raise ValueError(f"Only arch='sdpa' checkpoints are supported for Rust export (got '{cfg.arch}')")

    state_key = "ema_state_dict" if weights == "ema" else "model_state_dict"
    if state_key not in payload:
        raise ValueError(f"Checkpoint missing '{state_key}' (available: {list(payload.keys())})")
    sd = payload[state_key]

    def grab(name: str, expected_shape: Tuple[int, ...]) -> np.ndarray:
        if name not in sd:
            raise KeyError(f"Missing tensor '{name}' in {state_key}")
        arr = sd[name].detach().to(torch.float32).contiguous().cpu().numpy()
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"Tensor '{name}' has shape {tuple(arr.shape)}, expected {expected_shape}")
        return arr

    d = cfg.d_model
    ffn = cfg.ffn_dim
    tensors: List[np.ndarray] = [
        grab("global_bias", (1, 1, d)).reshape(d),
        grab("pile_proj.weight", (d, cfg.pile_feat_dim)),
        grab("pile_proj.bias", (d,)),
        grab("card_id_emb.weight", (cfg.card_vocab_size, d)),
        grab("global_proj.weight", (d, cfg.global_feat_dim)),
        grab("global_proj.bias", (d,)),
    ]

    for layer in range(cfg.n_layers):
        p = f"blocks.{layer}"
        tensors.extend(
            [
                grab(f"{p}.norm1.weight", (d,)),
                grab(f"{p}.norm1.bias", (d,)),
                grab(f"{p}.qkv.weight", (3 * d, d)),
                grab(f"{p}.qkv.bias", (3 * d,)),
                grab(f"{p}.proj.weight", (d, d)),
                grab(f"{p}.proj.bias", (d,)),
                grab(f"{p}.norm2.weight", (d,)),
                grab(f"{p}.norm2.bias", (d,)),
                grab(f"{p}.fc1.weight", (ffn, d)),
                grab(f"{p}.fc1.bias", (ffn,)),
                grab(f"{p}.fc2.weight", (d, ffn)),
                grab(f"{p}.fc2.bias", (d,)),
            ]
        )

    tensors.extend(
        [
            grab("final_norm.weight", (d,)),
            grab("final_norm.bias", (d,)),
            grab("pile_policy_head.weight", (1, d)).reshape(d),
            grab("pile_policy_head.bias", (1,)),
            grab("pass_policy_head.weight", (1, d)).reshape(d),
            grab("pass_policy_head.bias", (1,)),
            grab("value_head.0.weight", (d // 2, d)),
            grab("value_head.0.bias", (d // 2,)),
            grab("value_head.2.weight", (1, d // 2)).reshape(d // 2),
            grab("value_head.2.bias", (1,)),
        ]
    )

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<8s9I",
        MAGIC,
        cfg.num_piles,
        cfg.pile_feat_dim,
        cfg.global_feat_dim,
        cfg.card_vocab_size,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.ffn_dim,
        DTYPE_F32,
    )

    total_params = 0
    with out_p.open("wb") as f:
        f.write(header)
        for arr in tensors:
            arr_le = np.ascontiguousarray(arr, dtype="<f4")
            total_params += arr_le.size
            f.write(arr_le.tobytes())

    file_bytes = out_p.stat().st_size
    expected_bytes = len(header) + total_params * 4
    assert file_bytes == expected_bytes, f"Size mismatch: {file_bytes} != {expected_bytes}"
    return {
        "checkpoint": str(ckpt_path),
        "weights": weights,
        "out": str(out_p),
        "params": total_params,
        "bytes": file_bytes,
        "config": cfg.to_dict(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export DominionTransformer checkpoint to DOMRL001 binary for Rust.")
    p.add_argument("--checkpoint", required=True, help="Path to PyTorch .pt checkpoint")
    p.add_argument("--out", required=True, help="Output .bin weights path")
    p.add_argument("--weights", default="ema", choices=["ema", "live"], help="Which state dict to export")
    args = p.parse_args()

    info = export_checkpoint(args.checkpoint, args.out, weights=args.weights)
    print(
        f"Exported {info['weights']} weights ({info['params']:,} params, {info['bytes'] / (1024 * 1024):.2f} MiB) "
        f"-> {info['out']}"
    )


if __name__ == "__main__":
    main()
