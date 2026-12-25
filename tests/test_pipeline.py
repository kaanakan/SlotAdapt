"""The pipeline end to end on the CPU, with tiny random networks in place of DINOv2 and Stable Diffusion."""
import json

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DPMSolverMultistepScheduler, UNet2DConditionModel
from PIL import Image

from slotadapt import SlotAdaptPipeline, Slots
from slotadapt.model import SlotAttention, SlotUNet


class TinyEncoder(torch.nn.Module):
    def forward(self, img):  # 14 px patches, colours repeated to 768 channels
        x = torch.nn.functional.avg_pool2d(img.permute(0, 3, 1, 2).float() / 255, 14)
        return x.flatten(2).transpose(1, 2).repeat(1, 1, 256)


@pytest.fixture(scope="module", params=["coco", "voc"])
def pipe(request):
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=8, block_out_channels=(32, 64), layers_per_block=1, norm_num_groups=8, cross_attention_dim=48,
                                attention_head_dim=8, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    vae = AutoencoderKL(block_out_channels=(8, 8, 8, 8), norm_num_groups=4, layers_per_block=1,
                        down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4)
    coco = request.param == "coco"
    slot = SlotAttention([32, 64], 48, "slots" if coco else "features", coco)
    p = SlotAdaptPipeline(TinyEncoder(), slot, SlotUNet(unet, torch.float32), vae, DPMSolverMultistepScheduler(),
                          {"dataset": request.param, "resolution": [[0, 64]]})
    p.set_progress_bar_config(disable=True)
    return p.to("cpu")


def g():
    return torch.Generator().manual_seed(0)


def images(n):
    return [Image.fromarray(np.random.default_rng(i).integers(0, 255, (300, 500, 3), np.uint8)) for i in range(n)]


def test_encode_reconstruct_and_edit(pipe):
    s, other = pipe.encode(images(2), g()), pipe.encode(images(3)[1:], g())
    assert s.slots.shape == (2, 7, 768) and s.masks.shape == (2, 448, 448) and s.masks.max() < 7
    out = pipe(s, num_inference_steps=2, generator=g()).images
    assert [i.size for i in out] == [(64, 64)] * 2
    same = pipe(images(2), num_inference_steps=2, latents=torch.randn((2, 4, 8, 8), generator=g()), output_type="np", generator=g()).images
    assert np.array_equal(np.stack([np.asarray(i) for i in out]), same)
    for edited in (s.remove([0, 6]), s.replace(1, other, [2, 3])):
        assert not np.array_equal(pipe(edited, num_inference_steps=2, generator=g(), output_type="np").images, same)


def test_saving_keeps_the_weights_and_drops_machine_settings(pipe, tmp_path):
    from safetensors.torch import load_file
    pipe.model_config = {**pipe.model_config, "cache": "/somewhere", "accum": 2}
    pipe.save_pretrained(tmp_path)
    assert json.loads((tmp_path / "config.json").read_text()) == {"dataset": pipe.model_config["dataset"], "resolution": [[0, 64]]}
    saved = load_file(tmp_path / "model.safetensors")
    assert torch.equal(saved["slot.slot_mu"], pipe.slot_attention.slot_mu) and any(k.startswith("net.up.") for k in saved)


def test_edits_touch_only_the_chosen_slot():
    a, b = (Slots(torch.arange(2 * 3 * 768.).view(2, 3, 768) + k, torch.zeros(2, 768)) for k in (0, 1e6))
    r = a.remove([0, 2]).slots
    assert torch.equal(r[0], a.slots[0, 1:]) and torch.equal(r[1], a.slots[1, :2])
    w = a.replace(1, b, 0).slots
    assert torch.equal(w[:, 1], b.slots[:, 0]) and torch.equal(w[:, [0, 2]], a.slots[:, [0, 2]])
    for bad in (3, -1):
        with pytest.raises(IndexError):
            a.remove(bad)


def test_the_scheduler_can_be_swapped(pipe):
    old, pipe.scheduler = pipe.scheduler, DDIMScheduler.from_config(pipe.scheduler.config)
    assert pipe(images(1), num_inference_steps=2, generator=g(), size=32).images[0].size == (32, 32)
    pipe.scheduler = old
