"""FG-ARI, mBO and mIoU from one confusion matrix per image, on the GPU.

The plain names (`fg_ari`, `mbo_i`, ...) reproduce the evaluator used in the paper, including its batch-nanmean over
16 images and ids left empty by overlap removal counting as IoU 0. `corrected/*` averages over images with
foreground and over ids that have valid pixels, and keeps objects as foreground in crops without background.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def confusion(gt: torch.Tensor, pred: torch.Tensor, overlap: torch.Tensor, n_gt: int, n_pred: int):
    """gt/pred: [B, P] int ids, overlap: [B, P] bool -> [B, n_gt, n_pred + 1] counts.

    Overlap pixels become GT background and move to an extra predicted cluster.
    """
    B = gt.shape[0]
    gt = torch.where(overlap, 0, gt.long())
    pred = torch.where(overlap, n_pred, pred.long())
    flat = (torch.arange(B, device=gt.device)[:, None] * n_gt + gt) * (n_pred + 1) + pred
    return torch.bincount(flat.flatten(), minlength=B * n_gt * (n_pred + 1)).view(B, n_gt, n_pred + 1).double()


def fg_ari(C: torch.Tensor) -> torch.Tensor:
    """C: [B, G, K] with GT background in row 0. Degenerate images score 1, as in the original."""
    N = C[:, 1:]
    a, b = N.sum(2), N.sum(1)
    n = a.sum(1)
    r = (N * (N - 1)).sum((1, 2))
    ai, bi = (a * (a - 1)).sum(1), (b * (b - 1)).sum(1)
    expected = ai * bi / (n * (n - 1)).clamp(min=1)
    denom = (ai + bi) / 2 - expected
    return torch.where(denom != 0, (r - expected) / torch.where(denom != 0, denom, 1), 1.0)


def _iou(C: torch.Tensor) -> torch.Tensor:
    union = C.sum(2, keepdim=True) + C.sum(1, keepdim=True) - C
    return C / (union + 1e-8)


def per_image(gt, pred, overlap, n_pred: int, has_bg=None) -> dict[str, np.ndarray]:
    """Per-image scores. gt ids must be compact before overlap removal (as cached).

    has_bg: [B] bool, whether the crop had background pixels; None means all did.
    """
    gt, pred, overlap = gt.flatten(1).long(), pred.flatten(1), overlap.flatten(1).bool()
    C = confusion(gt, pred, overlap, int(gt.max()) + 1, n_pred)
    iou = _iou(C)
    present = C.sum(2) > 0
    # The original one-hot width shrinks when the highest ids vanish under overlap.
    idx = torch.arange(C.shape[1], device=C.device)
    width = torch.where(present, idx, 0).amax(1) + 1
    in_range = idx[None] < width[:, None]
    fg = in_range.clone()
    fg[:, 0] = False
    best = iou.amax(2)
    paper_mbo = torch.where(fg.any(1), (best * fg).sum(1) / fg.sum(1).clamp(min=1), torch.nan)

    fixed = C
    if has_bg is not None and not has_bg.all():
        fixed = confusion(gt + (~has_bg).long()[:, None], pred, overlap, int(gt.max()) + 2, n_pred)
    ok = fixed.sum(2) > 0
    ok[:, 0] = False
    mbo = torch.where(ok.any(1), (_iou(fixed).amax(2) * ok).sum(1) / ok.sum(1).clamp(min=1), torch.nan)

    iou_np, width_np = iou.cpu().numpy(), width.cpu().numpy()
    miou = np.empty(len(iou_np))
    for i, w in enumerate(width_np):
        m = iou_np[i, :w]
        rows, cols = linear_sum_assignment(m, maximize=True)
        miou[i] = m[rows, cols].sum() / w
    return {
        "ari_paper": fg_ari(C).cpu().numpy(),
        "ari": fg_ari(fixed).cpu().numpy(),
        "mbo_paper": paper_mbo.cpu().numpy(),
        "mbo": mbo.cpu().numpy(),
        "miou_paper": miou,
        "has_fg": ok.any(1).cpu().numpy(),
    }


def paper_mean(x: np.ndarray, batch: int = 16) -> float:
    """Batch nanmean, weighted by batch size; all-nan batches are skipped."""
    total = count = 0.0
    for i in range(0, len(x), batch):
        b = x[i:i + batch]
        if np.isnan(b).all():
            continue
        total += np.nanmean(b) * len(b)
        count += len(b)
    return total / count


def summarize(inst: dict[str, np.ndarray], sem: dict[str, np.ndarray]) -> dict[str, float]:
    fg_i, fg_s = inst["has_fg"], sem["has_fg"]
    out = {
        "fg_ari": paper_mean(inst["ari_paper"]),
        "mbo_i": paper_mean(inst["mbo_paper"]),
        "mbo_c": paper_mean(sem["mbo_paper"]),
        "miou_i": paper_mean(inst["miou_paper"]),
        "miou_c": paper_mean(sem["miou_paper"]),
        "corrected/fg_ari": float(inst["ari"][fg_i].mean()),
        "corrected/mbo_i": float(inst["mbo"][fg_i].mean()),
        "corrected/mbo_c": float(sem["mbo"][fg_s].mean()),
    }
    out = {k: 100.0 * float(v) for k, v in out.items()}
    out["n_images"], out["n_valid"] = len(fg_i), int(fg_i.sum())
    return out
