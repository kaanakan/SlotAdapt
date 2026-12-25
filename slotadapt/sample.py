"""Reconstruct images from their slots, and edit them by removing or swapping slots.

  python -m slotadapt.sample path/to/model a.jpg b.jpg c.jpg --out grid.jpg

Each row: input, slot masks (white outline: the edited slot), reconstruction, that slot removed, and that slot
replaced by the outlined slot of the next image.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from slotadapt.data import crop
from slotadapt.pipeline import Slots, SlotAdaptPipeline

COLORS = np.array([[230, 60, 60], [60, 140, 230], [70, 190, 90], [240, 180, 40], [160, 90, 200], [40, 190, 190], [240, 130, 190]])


def pick_object(masks, num_slots):
    """The most object-like slot: 3-45 % of the image and the least of it on the image border."""
    one = F.one_hot(masks, num_slots).float()
    area, border = one.mean((1, 2)), torch.cat((one[:, 0], one[:, -1], one[:, :, 0], one[:, :, -1]), 1).mean(1)
    return (border / area.clamp_min(1e-6) + 1e3 * ((area < 0.03) | (area > 0.45))).argmin(1)


def edit_grid(pipe: SlotAdaptPipeline, images: list[np.ndarray], seed: int = 0) -> Image.Image:
    g = lambda: torch.Generator(pipe.device).manual_seed(seed)
    s = pipe.encode(images, g())
    obj = pick_object(s.masks, s.slots.shape[1])
    following = Slots(s.slots.roll(-1, 0), s.pooled.roll(-1, 0))
    views = [pipe(x, generator=g(), output_type="np").images for x in (s, s.remove(obj), s.replace(obj, following, obj.roll(-1)))]
    rows = []
    for i, image in enumerate(images):
        lab, edge = s.masks[i].cpu().numpy(), np.zeros((448, 448), bool)
        o = lab == int(obj[i])
        overlay = (0.45 * image + 0.55 * COLORS[lab % len(COLORS)]).astype(np.uint8)
        edge[3:-3, 3:-3] = o[3:-3, 3:-3] & ~(o[:-6, 3:-3] & o[6:, 3:-3] & o[3:-3, :-6] & o[3:-3, 6:])
        overlay[edge] = 255
        rows.append(np.concatenate([np.asarray(Image.fromarray(v).resize((256, 256), Image.LANCZOS))
                                    for v in (image, overlay, *(v[i] for v in views))], 1))
    return Image.fromarray(np.concatenate(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="folder, .safetensors file or Hub id")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("grid.jpg"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    edit_grid(SlotAdaptPipeline.from_pretrained(a.model), [crop(p.read_bytes(), 448) for p in a.images], a.seed).save(a.out)
    print(a.out)
