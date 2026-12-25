"""Train SlotAdapt.

  torchrun --nproc_per_node 8 -m slotadapt.train configs/coco.yaml --out runs/coco_s1 --seed 1

Stops and resumes at any step: rerun the same command. The result depends on the seed and the global batch,
not on the number of GPUs (up to floating-point summation order).
"""
from __future__ import annotations

import os

# torch.compile's worker pool can hang when many ranks compile at once: compile inside each process
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict, dataclass, fields  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from slotadapt.data import TrainData  # noqa: E402
from slotadapt.evaluate import evaluate, save_model  # noqa: E402
from slotadapt.model import VAE_SCALE, build, joint_guidance, trainable  # noqa: E402


@dataclass
class Config:
    dataset: str                       # coco | voc
    steps: int
    batch: int                         # global
    lr_slots: float
    lr_adapters: float
    cache: str = "cache"
    seed: int = 0
    num_slots: int = 7
    warmup: int = 2500                 # steps
    decay_from: int = -1               # cosine decay from this step to the end; -1: constant
    decay_to: float = 0.1              # final learning rate / peak
    decay_slots: bool = True           # False: only the adapters (and UNet layers) decay
    weight_decay: float = 0.01
    clip: float = 1.0                  # gradient norm; 0 turns clipping off
    ema: float = 0.9999
    guidance: float = 0.025            # weight of the attention guidance
    guidance_start: int = 40000        # 0 before this step
    guidance_full: int = 50000         # full weight from here on
    guidance_jump: bool = False        # True: start at guidance * step / guidance_full instead of 0
    slot_pull: tuple = ((0, 1.0),)     # (step, value) knots, linear in between: weight of the slot side of the guidance
    resolution: tuple = ((0, 256),)    # (step, pixels): image size seen by the diffusion model from that step on
    unet_layers: tuple = ()            # "text", "proj": UNet projections to train; () keeps the UNet frozen
    unet_from: int = 0
    lr_unet: float = 0.0
    unet_float32: bool = False         # needed for SD 2.1, whose bf16 slot gradients are wrong
    accum: int = 1                     # backward passes per step and GPU, to save memory
    compile: bool = True

    def __post_init__(self):
        for k in ("slot_pull", "resolution"):
            setattr(self, k, tuple(tuple(x) for x in getattr(self, k)))
        self.unet_layers = tuple(self.unet_layers)
        assert self.dataset in ("coco", "voc") and (self.dataset == "coco" or self.unet_float32)
        assert bool(self.unet_layers) == (self.lr_unet > 0)


def load_config(path, **override) -> Config:
    import yaml
    raw = {**yaml.safe_load(Path(path).read_text()), **{k: v for k, v in override.items() if v is not None}}
    unknown = set(raw) - {f.name for f in fields(Config)}
    if unknown:
        raise SystemExit(f"unknown options in {path}: {sorted(unknown)}")
    return Config(**raw)


# ---------- schedules ----------
def lr_factor(cfg, step, decays=True):
    f = min(1.0, step / cfg.warmup) if cfg.warmup else 1.0
    if decays and 0 <= cfg.decay_from < step:
        cosine = 0.5 * (1 + math.cos(math.pi * (step - cfg.decay_from) / (cfg.steps - cfg.decay_from)))
        f *= cfg.decay_to + (1 - cfg.decay_to) * cosine
    return f


def guidance_at(cfg, step):
    if not cfg.guidance or step < cfg.guidance_start:
        return 0.0
    if cfg.guidance_jump:
        return cfg.guidance * min(1.0, step / cfg.guidance_full)
    return cfg.guidance * min(1.0, (step - cfg.guidance_start) / max(1, cfg.guidance_full - cfg.guidance_start))


def slot_pull_at(cfg, step):
    """Linear between knots; two knots at one step make a jump, whose second value holds from that step on."""
    past = [k for k in cfg.slot_pull if k[0] <= step]
    later = [k for k in cfg.slot_pull if k[0] > step]
    (s0, v0) = past[-1]
    if not later:
        return v0
    (s1, v1) = later[0]
    return v0 + (v1 - v0) * (step - s0) / (s1 - s0)


def resolution_at(cfg, step):
    return [px for s, px in cfg.resolution if s <= step][-1]


# ---------- loss ----------
def entropy(p):
    return -(p.detach().float() * p.detach().float().clamp_min(1e-9).log()).sum(-1).mean()


def make_loss(encoder, slot, net, alphas, v_pred, guided):
    def loss_fn(img, moments, flip, eps, noise, t, slot_noise, guidance):
        """guidance: [weight, slot pull]. -> loss, [diffusion mse, guidance term, slot-mask and UNet-mask entropy]."""
        with torch.no_grad():
            mean, logvar = moments.float().chunk(2, 1)
            x0 = (mean + torch.exp(0.5 * logvar) * eps) * VAE_SCALE
            a = alphas[t].view(-1, 1, 1, 1)
            xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
            target = a.sqrt() * noise - (1 - a).sqrt() * x0 if v_pred else noise
            feat = encoder(torch.where(flip.view(-1, 1, 1, 1), img.flip(2), img)).float()
        slots, register, attn = slot(feat, slot_noise)
        pred, unet_attn = net(xt.contiguous(memory_format=torch.channels_last), t, slots, register, guided)
        mse = (pred.float() - target).square().mean((1, 2, 3)).mean()
        loss, aux, unet_entropy = mse, torch.zeros_like(mse), torch.zeros_like(mse)
        if guided:
            if unet_attn.shape[1] != attn.shape[1]:  # resize the UNet map to the slot grid
                m, n = int(unet_attn.shape[1] ** 0.5), int(attn.shape[1] ** 0.5)
                unet_attn = F.interpolate(unet_attn.float().transpose(1, 2).unflatten(-1, (m, m)), size=(n, n),
                                          mode="bilinear").flatten(2).transpose(1, 2)
            aux = joint_guidance(attn, unet_attn, guidance[1])
            loss, unet_entropy = loss + guidance[0] * aux, entropy(unet_attn)
        return loss, torch.stack((mse.detach(), aux.detach(), entropy(attn), unet_entropy))
    return loss_fn


def average_gradients(tensors, world):
    """One flat bf16 all-reduce: every rank applies the identical update, with half the traffic."""
    flat = torch.cat([t.flatten() for t in tensors]).div_(world).bfloat16()
    dist.all_reduce(flat)
    flat = flat.float()
    torch._foreach_copy_(tensors, [f.view_as(t) for f, t in zip(flat.split([t.numel() for t in tensors]), tensors)])


# ---------- training ----------
def train(cfg: Config, out: Path, save_every: int, eval_every: int, log_every: int = 100, stop_at: int | None = None):
    rank, world = dist.get_rank(), dist.get_world_size()
    main, B = rank == 0, cfg.batch
    assert B % (world * cfg.accum) == 0, "the global batch must divide evenly over GPUs and accumulation steps"
    mine = slice(rank * (B // world), (rank + 1) * (B // world))
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    encoder, slot, net, alphas, v_pred = build(cfg.dataset, cfg.num_slots, torch.float32 if cfg.unet_float32 else torch.bfloat16,
                                               cfg.unet_layers, cfg.seed)
    named = trainable(slot, net)
    params, ema = list(named.values()), [p.detach().clone() for p in named.values()]
    part = lambda f: [p for n, p in named.items() if f(n)]
    is_unet, is_slot = lambda n: n.startswith("net.unet."), lambda n: n.startswith("slot.")
    groups = [{"params": part(is_slot), "peak": cfg.lr_slots, "decays": cfg.decay_slots, "from": 0},
              {"params": part(lambda n: not is_slot(n) and not is_unet(n)), "peak": cfg.lr_adapters, "decays": True, "from": 0}]
    if cfg.unet_layers:  # no weight decay: it would pull pretrained weights towards zero
        groups.append({"params": part(is_unet), "peak": cfg.lr_unet, "decays": True, "from": cfg.unet_from, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=cfg.lr_adapters, weight_decay=cfg.weight_decay, fused=True)

    step, last, config = 0, out / "last.pt", json.loads(json.dumps(asdict(cfg)))
    if last.exists():
        s = torch.load(last, map_location="cuda", weights_only=True)
        free = ("cache", "compile", "accum")
        changed = [k for k in config if k not in free and s["config"].get(k) != config[k]]
        if changed:
            raise SystemExit(f"{last} was trained with other settings: {changed}. Use another --out.")
        torch._foreach_copy_([p.data for p in params], s["params"])
        torch._foreach_copy_(ema, s["ema"])
        opt.load_state_dict({"state": s["opt"]["state"], "param_groups": opt.state_dict()["param_groups"]})
        step = s["step"]

    def checkpoint():
        if not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError(f"non-finite weights at step {step}; keeping the previous checkpoint")
        torch.save({"step": step, "params": [p.detach() for p in params], "ema": ema, "opt": opt.state_dict(),
                    "config": config}, out / "last.tmp")
        os.replace(out / "last.tmp", last)

    def score():
        backup = [p.detach().clone() for p in params]
        torch._foreach_copy_([p.data for p in params], ema)
        r = evaluate(encoder, slot, Path(cfg.cache) / f"{cfg.dataset}_val.npz")
        torch._foreach_copy_([p.data for p in params], backup)
        return r

    def log(record):
        if main:
            print(json.dumps(record), flush=True)
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

    loss_fn = make_loss(encoder, slot, net, alphas, v_pred, cfg.guidance > 0)
    if cfg.compile:
        loss_fn = torch.compile(loss_fn)
    data = TrainData(cfg, step, rank, world)
    window, t0, end = [], time.time(), min(cfg.steps, stop_at or cfg.steps)
    while step < end:
        px = resolution_at(cfg, step)
        g = torch.Generator("cuda").manual_seed(cfg.seed * 1_000_003 + step)
        img, moments, flip = data.next(px)
        eps, noise = (torch.randn((B, 4, px // 8, px // 8), device="cuda", generator=g) for _ in range(2))
        t = torch.randint(0, len(alphas), (B,), device="cuda", generator=g)
        slot_noise = torch.randn(B, cfg.num_slots, 768, device="cuda", generator=g)
        batch = [img, moments, flip, *(x[mine] for x in (eps, noise, t, slot_noise))]
        guidance = torch.tensor((guidance_at(cfg, step), slot_pull_at(cfg, step)), device="cuda")
        stats, m = 0, len(img) // cfg.accum
        for i in range(0, len(img), m):
            loss, s = loss_fn(*(x[i:i + m] for x in batch), guidance)
            (loss / cfg.accum).backward()
            stats = stats + s / cfg.accum
        if world > 1:
            average_gradients([p.grad for p in params], world)
        norm = torch.nn.utils.get_total_norm([p.grad for p in params])
        if cfg.clip:
            torch.nn.utils.clip_grads_with_norm_(params, cfg.clip, norm)
        for group in opt.param_groups:
            late = min(1.0, max(0, step + 1 - group["from"]) / max(1, cfg.warmup)) if group["from"] else 1.0
            group["lr"] = group["peak"] * lr_factor(cfg, step + 1, group["decays"]) * late
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        torch._foreach_lerp_(ema, [p.data for p in params], 1 - min(cfg.ema, (1 + step) / (10 + step)))
        window.append(torch.cat((stats, norm.detach()[None])))
        if step % log_every == 0:
            x = torch.stack(window).mean(0)
            if world > 1:
                dist.all_reduce(x)
                x /= world
            x = x.tolist()
            if not all(map(math.isfinite, x)):
                raise FloatingPointError(f"non-finite loss at step {step}: {x}")
            log({"step": step, "mse": x[0], "guidance": x[1], "slot_entropy": x[2], "unet_entropy": x[3], "grad_norm": x[4],
                 "images_per_s": round(B * len(window) / (time.time() - t0), 1)})
            window, t0 = [], time.time()
        if main and (step % save_every == 0 or step == end):
            checkpoint()
        if main and eval_every and step % eval_every == 0 and step < cfg.steps:
            log({"step": step, "val": score()})
    data.close()
    if step == cfg.steps and main:
        log({"step": step, "val": score()})
        save_model(out / "model.safetensors", dict(zip(named, ema)), asdict(cfg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", help="folder written by slotadapt.data")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--accum", type=int)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=0, help="also score the validation set during training; 0: only at the end")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--stop-at", type=int, help="save and stop at this step; rerun to continue")
    a = ap.parse_args()
    cfg = load_config(a.config, cache=a.cache, seed=a.seed, accum=a.accum)
    for k, v in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"), ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29500")):
        os.environ.setdefault(k, v)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    a.out.mkdir(parents=True, exist_ok=True)
    train(cfg, a.out, a.save_every, a.eval_every, a.log_every, a.stop_at)
    dist.barrier()
    os._exit(0)  # the loader's worker pool can block a normal interpreter exit


if __name__ == "__main__":
    main()
