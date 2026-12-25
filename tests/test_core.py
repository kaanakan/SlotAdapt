from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from slotadapt.data import TrainData, crop, eval_view
from slotadapt.metrics import per_image, summarize
from slotadapt.model import SlotAttention, joint_guidance
from slotadapt.train import guidance_at, load_config, lr_factor, resolution_at, slot_pull_at

CONFIGS = Path(__file__).parents[1] / "configs"


def score(gt, pred, ignore=None):
    gt, pred = torch.as_tensor(gt)[None], torch.as_tensor(pred)[None]
    ignore = torch.zeros_like(gt, dtype=torch.bool) if ignore is None else torch.as_tensor(ignore)[None]
    r = per_image(gt, pred, ignore, 7, (gt == 0).flatten(1).any(1))
    return summarize(r, r)


def test_perfect_masks_score_100_and_label_order_does_not_matter():
    gt = np.zeros((40, 40), int)
    gt[5:15, 5:15], gt[20:35, 20:35] = 1, 2
    r = score(gt, np.array([4, 0, 2])[gt])
    assert r["fg_ari"] == pytest.approx(100) and r["mbo_i"] == pytest.approx(100)


def test_splitting_an_object_lowers_both_metrics():
    gt = np.zeros((40, 40), int)
    gt[5:15, 5:15], gt[20:36, 20:36] = 1, 2
    pred = gt.copy()
    pred[28:36, 20:36] = 3
    r = score(gt, pred)
    assert r["fg_ari"] < 80 and r["mbo_i"] == pytest.approx(75)


def test_ignored_pixels_do_not_count():
    gt = np.zeros((40, 40), int)
    gt[5:15, 5:15], gt[20:35, 20:35] = 1, 2
    pred, ignore = gt.copy(), np.zeros_like(gt, bool)
    pred[20:22, 20:35], ignore[20:22, 20:35] = 5, True
    assert score(gt, pred, ignore)["mbo_i"] == pytest.approx(100)


def test_coco_schedules():
    c = load_config(CONFIGS / "coco.yaml")
    assert [slot_pull_at(c, s) for s in (0, 18749, 18750, 21250, 22500, 32500)] == [0.1, 0.1, 0.3, 0.3, 0.1, 0.1]
    assert slot_pull_at(c, 21875) == pytest.approx(0.2)
    assert [resolution_at(c, s) for s in (0, 14999, 15000, 32499)] == [256, 256, 512, 512]
    assert [guidance_at(c, s) for s in (0, 9999, 10500, 11000)] == [0, 0, 0.0125, 0.025]
    assert lr_factor(c, 977) == lr_factor(c, 18750) == 1 and lr_factor(c, 32500) == pytest.approx(0.1)


def test_voc_holds_the_slot_learning_rate_while_the_rest_decays():
    c = load_config(CONFIGS / "voc.yaml")
    assert lr_factor(c, 57500, c.decay_slots) == 1 and lr_factor(c, 57500) == pytest.approx(0.02)
    assert [slot_pull_at(c, s) for s in (0, 47500, 50000, 57500)] == [1, 1, 0.1, 0.1]


def test_paper_guidance_starts_with_a_jump():
    c = load_config(CONFIGS / "coco_iclr2025.yaml")
    assert [guidance_at(c, s) for s in (39999, 40000, 50000)] == pytest.approx([0, 0.02, 0.025])


def test_held_learning_rate_ignores_the_decay():
    c = load_config(CONFIGS / "coco.yaml")
    assert lr_factor(c, 32500, decays=False) == 1


def test_unknown_config_options_are_rejected(tmp_path):
    (tmp_path / "x.yaml").write_text((CONFIGS / "coco.yaml").read_text() + "\nsteps_typo: 3\n")
    with pytest.raises(SystemExit, match="steps_typo"):
        load_config(tmp_path / "x.yaml")


def test_guidance_equals_the_papers_bce_and_stays_finite_when_saturated():
    torch.manual_seed(0)
    a, b = (torch.randn(2, 9, 7).softmax(-1) for _ in range(2))
    paper = 0.5 * (F.binary_cross_entropy(a, b) + F.binary_cross_entropy(b, a))
    torch.testing.assert_close(joint_guidance(a, b), paper)
    z = (torch.eye(7)[None] * 40).requires_grad_()
    joint_guidance(z.softmax(-1), torch.full((1, 7, 7), 1 / 7)).backward()
    assert z.grad.isfinite().all() and z.grad.abs().max() < 1


def test_batches_do_not_depend_on_the_number_of_gpus():
    def batches(world):
        out = []
        for rank in range(world):
            d = SimpleNamespace(spans=[None] * 50, local=slice(rank * 8 // world, (rank + 1) * 8 // world),
                                cfg=SimpleNamespace(batch=8, steps=14, seed=3))
            out.append(list(TrainData._indices(d, 5)))
        return [(torch.cat([r[k][0] for r in out]).tolist(), torch.cat([r[k][1] for r in out]).tolist()) for k in range(9)]
    assert batches(1) == batches(2) == batches(4)


def test_slot_attention_masks_sum_to_one_and_every_parameter_trains():
    for learned, register in ((True, "slots"), (False, "features")):
        m = SlotAttention([32, 64], 48, register, learned)
        out, reg, attn = m(torch.randn(2, 1024, 768), torch.randn(2, 7, 768))
        torch.testing.assert_close(attn.sum(-1), torch.ones(2, 1024))
        (sum(o.square().mean() for o in out) + reg.square().mean()).backward()
        assert [n for n, p in m.named_parameters() if p.grad is None] == []


def test_evaluation_crop_makes_ids_consecutive():
    image, inst = np.zeros((300, 500, 3), np.uint8), np.zeros((300, 500), np.int32)
    inst[100:200, 200:300], inst[0:20, 0:20] = 9, 4  # the second object is cut away by the center crop
    _, i, _, _, has_bg = eval_view(image, inst, inst, np.zeros_like(inst))
    assert i.shape == (448, 448) and set(np.unique(i)) == {0, 1} and has_bg.all()
