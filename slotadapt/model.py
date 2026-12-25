"""Slot attention on frozen DINOv2 features, and slot adapters inside a frozen Stable Diffusion UNet."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DINO = ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415")
SD15 = ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
SD21 = ("sd2-community/stable-diffusion-2-1", "bb2154823665391b4fb29b0b9cf82a198964ee05")
DECODER = {"coco": SD15, "voc": SD21}
VAE_SCALE = 0.18215
GUIDE_UP_BLOCK = 2  # third up block: the adapter whose attention is compared with the slot masks


class Encoder(nn.Module):
    """Frozen DINOv2 ViT-B/14 at 448 px: uint8 [B, 448, 448, 3] -> normalised patch tokens [B, 1024, 768], in bf16."""

    def __init__(self, res: int = 448):
        super().__init__()
        from transformers import Dinov2Model
        self.net, n = Dinov2Model.from_pretrained(DINO[0], revision=DINO[1], attn_implementation="sdpa"), res // 14
        self.net.requires_grad_(False).eval()
        # position embeddings for n x n patches exactly as in the torch.hub model (0.1 offset)
        emb = self.net.embeddings
        cls, patch = emb.position_embeddings[:, :1], emb.position_embeddings[:, 1:]
        patch = patch.view(1, 37, 37, -1).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, scale_factor=((n + 0.1) / 37,) * 2, mode="bicubic", antialias=False)
        assert patch.shape[-2:] == (n, n)
        self.net.to(torch.bfloat16)
        self.register_buffer("pos", torch.cat((cls, patch.flatten(2).transpose(1, 2)), 1).bfloat16())
        emb.interpolate_pos_encoding = lambda *_: self.pos
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, img):
        x = (img.permute(0, 3, 1, 2).float() - self.mean) / self.std
        return self.net(x.bfloat16()).last_hidden_state[:, 1:]


class SlotAttention(nn.Module):
    """Slot attention plus the projections that turn slots into decoder inputs.

    register: "slots" builds the register token from the mean slot (COCO), "features" from mean-pooled
    encoder features (VOC). learned_init: one learned vector per slot (COCO), else a learned Gaussian (VOC).
    """

    def __init__(self, out_dims, text_dim, register, learned_init, num_slots=7, dim=768, iters=5, grid=32, eps=1e-6):
        super().__init__()
        assert register in ("slots", "features")
        self.register, self.iters, self.eps, self.scale = register, iters, eps, dim ** -0.5
        self.num_slots, self.learned_init = num_slots, learned_init
        c = (torch.arange(grid) + 0.5) / grid
        x, y = torch.meshgrid(c, c, indexing="xy")
        self.pos = nn.Module()
        self.pos.projection = nn.Conv2d(4, dim, 1)
        self.pos.register_buffer("pe", torch.stack((y, x, 1 - y, 1 - x))[None], persistent=False)
        self.in_layer_norm = nn.LayerNorm(dim)
        self.in_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.slot_mu = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, num_slots if learned_init else 1, dim)))
        if not learned_init:
            self.slot_log_sigma = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, 1, dim)))
        self.norm_inputs, self.norm_slots, self.norm_mlp = (nn.LayerNorm(dim) for _ in range(3))
        self.project_q, self.project_k, self.project_v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.out_layer_norm = nn.LayerNorm(dim)
        self.out_linear = nn.ModuleList(nn.Linear(dim, d) for d in out_dims)
        reg_in = dim if register == "features" else out_dims[-1]
        self.proj_layer_norm = nn.LayerNorm(reg_in)
        self.cls_token_proj_layer = nn.Linear(reg_in, text_dim)

    def attend(self, feat, noise=None):
        """feat [B, N, D] -> slots [B, S, D] and attention over slots [B, N, S].

        noise [B, S, D]: standard normal, used only by the Gaussian initialisation.
        """
        pos = self.pos.projection(self.pos.pe).flatten(2).transpose(1, 2)
        x = self.norm_inputs(self.in_mlp(self.in_layer_norm(feat + pos)))
        k, v = self.project_k(x) * self.scale, self.project_v(x)
        B, S, D = feat.shape[0], self.num_slots, feat.shape[2]
        slots = self.slot_mu.expand(B, -1, -1) if self.learned_init else self.slot_mu + self.slot_log_sigma.exp() * noise
        for _ in range(self.iters):
            attn = (k @ self.project_q(self.norm_slots(slots)).transpose(1, 2)).softmax(-1)
            w = attn + self.eps
            updates = (w / w.sum(1, keepdim=True)).transpose(1, 2) @ v
            slots = self.gru(updates.reshape(-1, D), slots.reshape(-1, D)).view(B, S, D)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attn

    def condition(self, slots, feat=None):
        """Slots -> one input per UNet width, and the register token that replaces the text."""
        s = self.out_layer_norm(slots)
        out = [f(s) for f in self.out_linear]
        pooled = feat.mean(1) if self.register == "features" else out[-1].mean(1)
        return out, self.cls_token_proj_layer(self.proj_layer_norm(pooled))[:, None]

    def forward(self, feat, noise=None):
        slots, attn = self.attend(feat, noise)
        return *self.condition(slots, feat), attn


class Adapter(nn.Module):
    """Slot cross-attention and a GEGLU feed-forward, both residual."""

    def __init__(self, dim, heads=8, head_dim=64):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.norm1, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, inner, bias=False) for _ in range(3))
        self.to_out = nn.Linear(inner, dim)
        self.ff_in, self.ff_out = nn.Linear(dim, dim * 8), nn.Linear(dim * 4, dim)

    def forward(self, h, slots, return_attn=False):
        B, C, H, W = h.shape
        x = h.flatten(2).transpose(1, 2)
        q, k, v = (f(t).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f, t in
                   ((self.to_q, self.norm1(x)), (self.to_k, slots), (self.to_v, slots)))
        attn = None
        if return_attn:
            probs = (q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5).softmax(-1)
            out, attn = probs @ v, probs.float().mean(1)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        x = x + self.to_out(out.transpose(1, 2).flatten(2))
        a, b = self.ff_in(self.norm3(x)).chunk(2, -1)
        x = x + self.ff_out(a * F.gelu(b))
        return x.transpose(1, 2).reshape(B, C, H, W).contiguous(memory_format=torch.channels_last), attn


class OneTokenCrossAttention:
    """Exact cross-attention for a single context token: a softmax over one key is 1, so the output is the value."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **_):
        assert encoder_hidden_states.shape[1] == 1 and attn.rescale_output_factor == 1 and not attn.residual_connection
        return attn.to_out[0](attn.to_v(encoder_hidden_states)).expand(-1, hidden_states.shape[1], -1)


class CastLinear(nn.Linear):
    """float32 weights, computed in the input's dtype: trainable layers inside a half-precision UNet."""

    def forward(self, x, *_):
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class CastConv2d(nn.Conv2d):
    def forward(self, x, *_):
        return self._conv_forward(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


UNET_LAYERS = {
    "text": ("attn2.to_v", "attn2.to_out.0"),  # register pathway; to_q and to_k have no effect with one token
    "proj": ("proj_in", "proj_out"),           # projections in and out of every transformer block
}


class SlotUNet(nn.Module):
    """Frozen diffusers UNet with a trainable slot adapter after each down and up block."""

    def __init__(self, unet, dtype=torch.bfloat16, train_layers=()):
        super().__init__()
        self.unet = unet.requires_grad_(False).eval()
        for name, m in unet.named_modules():
            if name.endswith("attn2"):
                m.set_processor(OneTokenCrossAttention())
        dims = list(unet.config.block_out_channels)
        self.down = nn.ModuleList(Adapter(d) for d in dims)
        self.up = nn.ModuleList(Adapter(d) for d in dims[::-1])
        unet.to(dtype)
        endings = tuple(e for g in train_layers for e in UNET_LAYERS[g])
        for name, m in unet.named_modules():
            if endings and name.endswith(endings) and isinstance(m, (nn.Linear, nn.Conv2d)):
                m.float().requires_grad_(True)
                m.__class__ = CastLinear if isinstance(m, nn.Linear) else CastConv2d

    def _adapt(self, adapter, h, slots, need_attn=False):
        half = h.dtype == torch.bfloat16
        with torch.autocast(h.device.type, torch.bfloat16, enabled=half):
            out, attn = adapter(h, slots, need_attn)
        return out.to(h.dtype), attn

    def forward(self, x, t, slots, register, need_attn=False):
        """Returns the UNet prediction and, if asked, one adapter's attention over slots [B, tokens, S]."""
        with torch.autocast(x.device.type, enabled=False):
            u = self.unet
            dtype = u.conv_in.weight.dtype
            x, register = x.to(dtype), register.to(dtype)
            temb = u.time_embedding(u.time_proj(t).to(dtype))
            h = u.conv_in(x)
            skips = [h]
            for i, block in enumerate(u.down_blocks):
                kw = {"encoder_hidden_states": register} if getattr(block, "has_cross_attention", False) else {}
                h, res = block(hidden_states=h, temb=temb, **kw)
                skips += res
                h, _ = self._adapt(self.down[i], h, slots[i])
            h = u.mid_block(h, temb, encoder_hidden_states=register)
            attn = None
            for i, block in enumerate(u.up_blocks):
                n = len(block.resnets)
                res, skips = tuple(skips[-n:]), skips[:-n]
                kw = {"encoder_hidden_states": register} if getattr(block, "has_cross_attention", False) else {}
                h = block(hidden_states=h, temb=temb, res_hidden_states_tuple=res, **kw)
                h, a = self._adapt(self.up[i], h, slots[-1 - i], need_attn and i == GUIDE_UP_BLOCK)
                attn = a if a is not None else attn
            return u.conv_out(u.conv_act(u.conv_norm_out(h))), attn


def joint_guidance(slot_attn, unet_attn, slot_pull=1.0):
    """Mean of two binary cross-entropies between the maps, each with the other map detached. Inputs [B, N, S].

    slot_pull weighs the term that trains the slots (1 = the paper). 1 - p is computed as the sum of the
    other slots: in float32 the plain formula gives gradient spikes once a mask saturates.
    """
    def term(p, q):
        rest, q = p @ (1 - torch.eye(p.shape[2], device=p.device, dtype=p.dtype)), q.detach()
        return -(q * p.clamp_min(1e-30).log() + (1 - q) * rest.clamp_min(1e-30).log()).mean()

    a, b = slot_attn.float(), unet_attn.float()
    return 0.5 * slot_pull * term(a, b) + 0.5 * term(b, a)


def build(dataset: str, num_slots: int = 7, unet_dtype=torch.bfloat16, train_layers=(), seed: int = 0, device="cuda"):
    """-> encoder, slot attention, SlotUNet, alphas_cumprod, whether the UNet predicts velocity."""
    from diffusers import DDPMScheduler, UNet2DConditionModel
    repo, revision = DECODER[dataset]
    unet = UNet2DConditionModel.from_pretrained(repo, revision=revision, subfolder="unet")
    sched = DDPMScheduler.from_pretrained(repo, revision=revision, subfolder="scheduler")
    torch.manual_seed(seed)
    slot = SlotAttention(unet.config.block_out_channels, unet.config.cross_attention_dim, num_slots=num_slots,
                         register={"coco": "slots", "voc": "features"}[dataset], learned_init=dataset == "coco")
    net = SlotUNet(unet, unet_dtype, train_layers)
    return Encoder().to(device), slot.to(device), net.to(device).to(memory_format=torch.channels_last), \
        sched.alphas_cumprod.to(device), sched.config.prediction_type == "v_prediction"


def trainable(slot, net) -> dict:
    """Named trainable tensors; UNet layers come last."""
    named = {**{f"slot.{k}": p for k, p in slot.named_parameters()},
             **{f"net.{k}": p for k, p in net.named_parameters() if p.requires_grad}}
    unet = [k for k in named if k.startswith("net.unet.")]
    return {**{k: p for k, p in named.items() if k not in unet}, **{k: named[k] for k in unet}}
