"""Score object masks: argmax over the slot-attention maps, upsampled to 448 px.

  python -m slotadapt.evaluate path/to/model --cache cache
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from slotadapt.metrics import per_image, summarize
from slotadapt.model import build, trainable


@lru_cache(maxsize=1)
def _eval_data(encoder, path: Path):
    z = np.load(path)
    img = z["img"]
    with torch.inference_mode():
        feats = torch.cat([encoder(torch.from_numpy(img[i:i + 100]).cuda()) for i in range(0, len(img), 100)])
    return feats, {k: torch.from_numpy(z[k]) for k in ("inst", "sem", "ignore", "has_bg")}


def masks(attn, size: int = 448):
    """[B, N, S] -> label maps [B, size, size]."""
    n = int(attn.shape[1] ** 0.5)
    return F.interpolate(attn.float().transpose(1, 2).unflatten(-1, (n, n)), size=size, mode="bilinear").argmax(1)


@torch.inference_mode()
def evaluate(encoder, slot, path: Path, batch: int = 100) -> dict:
    """Gaussian slot initialisation (VOC) is scored as the mean over three fixed noise seeds."""
    feats, gt = _eval_data(encoder, path)
    runs = []
    for seed in range(1 if slot.learned_init else 3):
        g, parts = torch.Generator("cuda").manual_seed(seed), {"inst": [], "sem": []}
        for i in range(0, len(feats), batch):
            feat, b = feats[i:i + batch].float(), {k: v[i:i + batch].cuda() for k, v in gt.items()}
            noise = torch.randn(len(feat), slot.num_slots, feat.shape[2], device="cuda", generator=g)
            pred = masks(slot.attend(feat, noise)[1])
            for c, k in enumerate(parts):
                parts[k].append(per_image(b[k], pred, b["ignore"], slot.num_slots, b["has_bg"][:, c]))
        cat = {k: {m: np.concatenate([p[m] for p in v]) for m in v[0]} for k, v in parts.items()}
        runs.append(summarize(cat["inst"], cat["sem"]))
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def save_model(path: Path, tensors: dict, cfg: dict) -> dict:
    """Write the trained tensors with the config in the file's metadata; returns that config."""
    from safetensors.torch import save_file
    cfg = {k: v for k, v in cfg.items() if k not in ("cache", "compile", "accum")}  # settings of one machine
    keep = {k: v.detach().contiguous().cpu() for k, v in tensors.items()}
    save_file(keep, str(path), metadata={"config": json.dumps(cfg)})
    return cfg


def load_model(path, device="cuda", revision=None):
    """path: a .safetensors file, a folder with model.safetensors, or a Hugging Face Hub id.

    -> config dict, encoder, slot attention, SlotUNet, alphas_cumprod, v_prediction flag."""
    from safetensors import safe_open
    p = Path(path)
    if p.is_dir():
        path = p / "model.safetensors"
    elif not p.exists():
        if p.suffix == ".safetensors" or str(path).count("/") != 1:
            raise FileNotFoundError(path)
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(str(path), "model.safetensors", revision=revision)
    with safe_open(str(path), "pt", device=str(device)) as f:
        cfg, tensors = json.loads(f.metadata()["config"]), {k: f.get_tensor(k) for k in f.keys()}
    encoder, slot, net, alphas, v_pred = build(cfg["dataset"], cfg["num_slots"],
                                               torch.float32 if cfg["unet_float32"] else torch.bfloat16, cfg["unet_layers"], device=device)
    named = trainable(slot, net)
    if set(named) != set(tensors):
        raise ValueError(f"{path} does not match the model: {sorted(set(named) ^ set(tensors))[:5]}")
    for k, p in named.items():
        p.data.copy_(tensors[k])
    return cfg, encoder, slot.eval(), net.eval(), alphas, v_pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="folder, .safetensors file or Hub id")
    ap.add_argument("--cache", type=Path, required=True)
    a = ap.parse_args()
    cfg, encoder, slot, *_ = load_model(a.model)
    r = evaluate(encoder, slot, a.cache / f"{cfg['dataset']}_val.npz")
    print(json.dumps({k: round(v, 2) for k, v in r.items()}, indent=1))
