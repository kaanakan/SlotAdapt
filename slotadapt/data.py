"""Dataset preparation (run once) and the training loader.

  python -m slotadapt.data coco --root /datasets/coco --cache /cache
  python -m slotadapt.data voc  --root /datasets/VOCdevkit/VOC2012 --cache /cache

COCO root: train2017/, val2017/, annotations/instances_val2017.json. VOC root: the VOC2012 folder.
Written per dataset: <cache>/<dataset>_train/{ids.json, jpeg.bin, jpeg_offsets.npy, lat256.npy, lat512.npy} with the
untouched JPEG bytes and the VAE moments of the original and flipped center crop, and <cache>/<dataset>_val.npz.
Uses every visible GPU for the VAE.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from queue import Queue

import cv2
import numpy as np
import torch
from PIL import Image

from slotadapt.model import DECODER


def square(im: Image.Image, size: int) -> np.ndarray:
    """Resize the short side, then center crop."""
    from torchvision.transforms import functional as TF
    return np.asarray(TF.center_crop(TF.resize(im.convert("RGB"), size, antialias=True), size))


def crop(jpeg: bytes, size: int) -> np.ndarray:
    return square(Image.open(io.BytesIO(jpeg)), size)


# ---------- preparation ----------
def _compact(m):
    ids, inv = np.unique(m, return_inverse=True)
    return inv.reshape(m.shape)


def eval_view(image, inst, sem, ignore, res=448):
    """Resize to cover res x res and center crop; masks with nearest neighbour; ids made consecutive."""
    h, w = image.shape[:2]
    f = max(res / h, res / w)
    size = (int(round(w * f)), int(round(h * f)))
    masks = np.stack((inst, sem, ignore), -1)
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    masks = cv2.resize(masks, size, interpolation=cv2.INTER_NEAREST)
    h, w = image.shape[:2]
    y, x = (0, (w - res) // 2) if h == res else ((h - res) // 2, 0)
    image, masks = image[y:y + res, x:x + res], masks[y:y + res, x:x + res]
    inst, sem = _compact(masks[..., 0]), _compact(masks[..., 1])
    has_bg = np.array([(masks[..., 0] == 0).any(), (masks[..., 1] == 0).any()])
    return image, inst.astype(np.uint8), sem.astype(np.uint8), masks[..., 2].astype(bool), has_bg


def coco_val(root: Path):
    """Pixels covered by more than one object are ignored, crowds are skipped."""
    from pycocotools.coco import COCO
    coco = COCO(str(root / "annotations/instances_val2017.json"))
    label = {c: i for i, c in enumerate(sorted(coco.getCatIds()))}
    for i in coco.getImgIds():
        info = coco.loadImgs(i)[0]
        image = cv2.cvtColor(cv2.imread(str(root / "val2017" / info["file_name"])), cv2.COLOR_BGR2RGB)
        inst = np.zeros((info["height"], info["width"]), np.int32)
        sem, count = np.zeros_like(inst), np.zeros_like(inst)
        for j, a in enumerate(coco.loadAnns(coco.getAnnIds(imgIds=i))):
            if a.get("ignore", False) or a.get("iscrowd", False):
                continue
            m = coco.annToMask(a) > 0
            inst[m], sem[m] = j + 1, label[a["category_id"]] + 1
            count[m] += 1
        yield f"{i:012d}", eval_view(image, inst, sem, (count > 1).astype(np.int32))


def voc_val(root: Path):
    for n in (root / "ImageSets/Segmentation/val.txt").read_text().split():
        image = np.array(Image.open(root / f"JPEGImages/{n}.jpg").convert("RGB"))
        sem = np.array(Image.open(root / f"SegmentationClass/{n}.png"))
        inst = np.array(Image.open(root / f"SegmentationObject/{n}.png"))
        ignore = (sem == 255) | (inst == 255)
        sem[ignore], inst[ignore] = 0, 0
        yield n, eval_view(image, inst, sem, ignore.astype(np.uint8))


def train_images(dataset: str, root: Path) -> list[Path]:
    if dataset == "coco":
        paths = sorted((root / "train2017").glob("*.jpg"))
        expected = 118287
    else:  # trainaug; the list is part of this package
        names = Path(__file__).with_name("voc_trainaug.txt").read_text().split()
        paths = [root / f"JPEGImages/{n}.jpg" for n in names]
        expected = 10582
    if len(paths) != expected:
        raise SystemExit(f"found {len(paths)} {dataset} training images under {root}, expected {expected}")
    return paths


@torch.inference_mode()
def _encode(rank: int, world: int, dataset: str, out: str, sizes: tuple):
    """One process per GPU; each writes its own range of the shared .npy files."""
    from diffusers import AutoencoderKL
    torch.cuda.set_device(rank)
    out = Path(out)
    vae = AutoencoderKL.from_pretrained(DECODER[dataset][0], revision=DECODER[dataset][1], subfolder="vae").cuda().eval()
    off, blob = np.load(out / "jpeg_offsets.npy"), np.memmap(out / "jpeg.bin", np.uint8, "r")
    mine = np.array_split(np.arange(len(off) - 1), world)[rank]
    with ThreadPoolExecutor(max(4, (os.cpu_count() or 8) // world)) as pool:
        for size in sizes:
            lat = np.load(out / f"lat{size}.npy.part", mmap_mode="r+")
            batch = 128 if size == 256 else 32
            views = pool.map(lambda i: crop(blob[off[i]:off[i + 1]].tobytes(), size), mine)
            for i in range(0, len(mine), batch):
                px = np.stack([next(views) for _ in mine[i:i + batch]])
                x = torch.from_numpy(px).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
                d = vae.encode(torch.cat((x, x.flip(-1)))).latent_dist
                m = torch.cat((d.mean, d.logvar), 1)
                if not torch.isfinite(m).all():
                    raise RuntimeError("non-finite VAE output")
                lat[mine[i:i + batch]] = m.unflatten(0, (2, len(px))).transpose(0, 1).half().cpu().numpy()
                if rank == 0 and i // batch % 50 == 0:
                    print(f"{size} px: {i}/{len(mine)} on GPU 0", flush=True)
            lat.flush()


def prepare(dataset: str, root: Path, cache: Path, sizes=(256, 512)):
    cache.mkdir(parents=True, exist_ok=True)
    val = cache / f"{dataset}_val.npz"
    if not val.exists():
        ids, rows = zip(*{"coco": coco_val, "voc": voc_val}[dataset](root))
        img, inst, sem, ignore, has_bg = (np.stack(c) for c in zip(*rows))
        np.savez(cache / "tmp_val.npz", img=img, inst=inst, sem=sem, ignore=ignore, has_bg=has_bg, ids=np.array(ids))
        os.replace(cache / "tmp_val.npz", val)
        print(f"{val}: {len(ids)} images")
    out = cache / f"{dataset}_train"
    out.mkdir(exist_ok=True)
    if not (out / "ids.json").exists():
        paths, offsets = train_images(dataset, root), [0]
        with open(out / "jpeg.bin", "wb") as f, ThreadPoolExecutor(16) as pool:
            for data in pool.map(Path.read_bytes, paths):
                f.write(data)
                offsets.append(offsets[-1] + len(data))
        np.save(out / "jpeg_offsets.npy", np.array(offsets))
        (out / "ids.json").write_text(json.dumps([p.stem for p in paths]))
    n = len(json.loads((out / "ids.json").read_text()))
    todo = tuple(s for s in sizes if not (out / f"lat{s}.npy").exists())
    for s in todo:
        np.lib.format.open_memmap(out / f"lat{s}.npy.part", "w+", np.float16, (n, 2, 8, s // 8, s // 8)).flush()
    if todo:
        world = torch.cuda.device_count()
        torch.multiprocessing.spawn(_encode, (world, dataset, str(out), todo), nprocs=world)
    for s in todo:
        os.replace(out / f"lat{s}.npy.part", out / f"lat{s}.npy")
    print(f"{out}: {n} images, latents at {sizes}")


# ---------- training loader ----------
_shm = _bufs = _file = None


def _worker_init(name, shape, path):
    global _shm, _bufs, _file
    _shm = SharedMemory(name)
    _bufs = np.ndarray(shape, np.uint8, _shm.buf)
    _file = os.open(path, os.O_RDONLY)


def _decode(slot, first, spans):
    for j, (offset, size) in enumerate(spans, first):
        _bufs[slot, j] = crop(os.pread(_file, size, offset), 448)


class TrainData:
    """Prefetched batches whose content depends only on (seed, step), so resuming and changing the GPU count is exact.

    Latents live on the GPU. The 448 px encoder crops are decoded by worker processes into shared, pinned memory.
    """

    def __init__(self, cfg, start: int, rank: int, world: int, depth: int = 12, workers: int = 10):
        d = Path(cfg.cache) / f"{cfg.dataset}_train"
        self.cfg, n = cfg, cfg.batch // world
        self.local = slice(rank * n, (rank + 1) * n)
        self.lat = {s: torch.from_numpy(np.load(d / f"lat{s}.npy")).cuda() for s in {s for _, s in cfg.resolution}}
        off = np.load(d / "jpeg_offsets.npy")
        self.spans = [(int(a), int(b - a)) for a, b in zip(off[:-1], off[1:])]
        self.free, self.ready, self.pending = Queue(), Queue(), []
        shape = (depth, n, 448, 448, 3)
        self.shm = SharedMemory(create=True, size=math.prod(shape))
        self.bufs = torch.from_numpy(np.ndarray(shape, np.uint8, self.shm.buf))
        if torch.cuda.cudart().cudaHostRegister(self.bufs.data_ptr(), self.bufs.nbytes, 0) != 0:
            raise RuntimeError("could not pin loader memory")
        for i in range(depth):
            self.free.put(i)
        self.pool = get_context("spawn").Pool(workers, _worker_init, (self.shm.name, shape, str(d / "jpeg.bin")))
        threading.Thread(target=self._fill, args=(start,), daemon=True).start()

    def _indices(self, start):
        n, B = len(self.spans), self.cfg.batch
        epoch, order = -1, None
        for step in range(start, self.cfg.steps):
            if step // (n // B) != epoch:
                epoch = step // (n // B)
                order = np.random.default_rng((self.cfg.seed, epoch)).permutation(np.arange(n))
            i = step % (n // B) * B
            flip = np.random.default_rng((self.cfg.seed, 1, step)).random(B) < 0.5
            yield (torch.from_numpy(np.sort(order[i:i + B])[self.local].copy()), torch.from_numpy(flip[self.local].copy()))

    def _fill(self, start):
        try:
            for idx, flip in self._indices(start):
                buf, spans = self.free.get(), [self.spans[i] for i in idx.tolist()]
                work = [self.pool.apply_async(_decode, (buf, j, spans[j:j + 8])) for j in range(0, len(spans), 8)]
                self.ready.put((buf, idx, flip, work))
        except BaseException as e:  # surface loader failures in the training loop
            self.ready.put(e)

    def next(self, size: int):
        """-> uint8 images [b, 448, 448, 3] (not flipped), VAE moments (flipped where flip), flip."""
        item = self.ready.get()
        if isinstance(item, BaseException):
            raise item
        buf, idx, flip, work = item
        for w in work:
            w.get(timeout=300)
        img, done = self.bufs[buf].cuda(non_blocking=True), torch.cuda.Event()
        done.record()
        idx, flip = idx.cuda(non_blocking=True), flip.cuda(non_blocking=True)
        self.pending.append((buf, done))
        while self.pending and (self.pending[0][1].query() or len(self.pending) > 2):
            b, e = self.pending.pop(0)
            e.synchronize()
            self.free.put(b)
        return img, self.lat[size][idx, flip.long()], flip

    def close(self):
        self.shm.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=("coco", "voc"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="diffusion image sizes; COCO 256 512, VOC 256")
    a, t = ap.parse_args(), time.time()
    prepare(a.dataset, a.root, a.cache, a.sizes or ((256, 512) if a.dataset == "coco" else (256,)))
    print(f"done in {time.time() - t:.0f} s")
