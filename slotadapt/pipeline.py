"""SlotAdapt as a diffusers pipeline: find objects, reconstruct an image from its slots, remove or swap objects.

  pipe = SlotAdaptPipeline.from_pretrained("path/to/model")     # local folder, .safetensors file or Hub id
  slots = pipe.encode(image)                                    # slots.masks: which slot owns each pixel
  pipe(slots).images[0]                                         # reconstruction
  pipe(slots.remove(2)).images[0]                               # without the object in slot 2
  pipe(slots.replace(2, pipe.encode(other), 4)).images[0]       # with slot 4 of another image in its place
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DiffusionPipeline, DPMSolverMultistepScheduler, ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from slotadapt.data import square
from slotadapt.evaluate import load_model, masks, save_model
from slotadapt.model import DECODER, trainable


@dataclass
class Slots:
    """The objects of B images. `index` below is one slot number, or one per image."""
    slots: torch.Tensor                 # [B, S, 768]
    pooled: torch.Tensor                # [B, 768], mean encoder feature; the VOC model's register token needs it
    masks: torch.Tensor | None = None   # [B, 448, 448], the slot of every pixel; None after an edit

    def _index(self, index):
        i = torch.as_tensor(index, device=self.slots.device).expand(len(self.slots))
        if i.min() < 0 or i.max() >= self.slots.shape[1]:
            raise IndexError(f"slot {index} does not exist: there are {self.slots.shape[1]} slots")
        return i

    def remove(self, index) -> "Slots":
        keep = torch.ones(self.slots.shape[:2], dtype=torch.bool, device=self.slots.device)
        keep[torch.arange(len(keep)), self._index(index)] = False
        return replace(self, slots=self.slots[keep].view(len(keep), -1, self.slots.shape[2]), masks=None)

    def replace(self, index, other: "Slots", other_index) -> "Slots":
        row, slots = torch.arange(len(self.slots)), self.slots.clone()
        slots[row, self._index(index)] = other.slots[row, other._index(other_index)]
        return replace(self, slots=slots, masks=None)


class SlotAdaptPipeline(DiffusionPipeline):
    def __init__(self, encoder, slot_attention, unet, vae, scheduler, model_config: dict | None = None):
        super().__init__()
        self.register_modules(encoder=encoder, slot_attention=slot_attention, unet=unet, vae=vae, scheduler=scheduler)
        self.model_config = model_config

    @classmethod
    def from_pretrained(cls, model, device="cuda", revision: str | None = None) -> "SlotAdaptPipeline":
        cfg, encoder, slot, net, *_ = load_model(model, device, revision)
        repo, base = DECODER[cfg["dataset"]]
        return cls(encoder, slot, net, AutoencoderKL.from_pretrained(repo, revision=base, subfolder="vae").to(device).eval(),
                   DPMSolverMultistepScheduler.from_pretrained(repo, revision=base, subfolder="scheduler"), cfg)

    @property
    def device(self) -> torch.device:
        return self.slot_attention.slot_mu.device

    def to(self, device) -> "SlotAdaptPipeline":
        """Moves the pipeline. Precisions are fixed per model: SD 2.1 needs float32 here."""
        for m in (self.encoder, self.slot_attention, self.unet, self.vae):
            m.to(device)
        return self

    def save_pretrained(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        cfg = save_model(folder / "model.safetensors", trainable(self.slot_attention, self.unet), self.model_config)
        (folder / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    @torch.no_grad()
    def encode(self, images, generator: torch.Generator | None = None) -> Slots:
        """PIL images or uint8 arrays, one or a list. The short side is resized to 448 px and the center cropped.

        generator: the VOC model starts from random slots, so its masks depend on it. The COCO model ignores it.
        """
        images = images if isinstance(images, (list, tuple)) else [images]
        x = np.stack([square(i if isinstance(i, Image.Image) else Image.fromarray(i), 448) for i in images])
        slot, device = self.slot_attention, self.device
        feat = self.encoder(torch.from_numpy(x).to(device)).float()
        noise = None if slot.learned_init else randn_tensor((len(x), slot.num_slots, feat.shape[2]), generator, device)
        slots, attn = slot.attend(feat, noise)
        return Slots(slots, feat.mean(1), masks(attn))

    @torch.no_grad()
    def __call__(self, image, num_inference_steps: int = 25, generator: torch.Generator | None = None,
                 latents: torch.Tensor | None = None, size: int | None = None, output_type: str = "pil"):
        """image: images to reconstruct, or `Slots`. size: pixels; the default is the size the model was trained at.
        output_type: "pil" or "np" (uint8). There is no text prompt and no classifier-free guidance."""
        if output_type not in ("pil", "np"):
            raise ValueError(f"output_type must be 'pil' or 'np', not {output_type!r}")
        s = image if isinstance(image, Slots) else self.encode(image, generator)
        condition = self.slot_attention.condition(s.slots, s.pooled[:, None])
        size, device = size or self.model_config["resolution"][-1][1], self.device
        if latents is None:
            latents = randn_tensor((len(s.slots), 4, size // 8, size // 8), generator, device)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        x = latents.to(device) * self.scheduler.init_noise_sigma
        for t in self.progress_bar(self.scheduler.timesteps):
            y = self.scheduler.scale_model_input(x, t).contiguous(memory_format=torch.channels_last)
            x = self.scheduler.step(self.unet(y, t.expand(len(x)), *condition)[0].float(), t, x).prev_sample
        out = torch.cat([self.vae.decode(z / self.vae.config.scaling_factor).sample for z in x.split(4)])
        out = ((out.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return ImagePipelineOutput(images=[Image.fromarray(i) for i in out] if output_type == "pil" else out)
