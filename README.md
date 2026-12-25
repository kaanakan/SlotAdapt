# Slot-Guided Adaptation of Pre-trained Diffusion Models for Object-Centric Learning and Compositional Generation (ICLR 2025)

[![paper](https://img.shields.io/badge/ArXiv-Paper-red)](https://arxiv.org/abs/2501.15878)
[![page](https://img.shields.io/badge/Project-Page-blue)](https://kaanakan.github.io/SlotAdapt/)
[![models](https://img.shields.io/badge/Pretrained-Models-yellow)](#pretrained-models)
[![diffusers](https://img.shields.io/badge/Diffusers-Pipeline-brightgreen)](#quick-start)
[![license](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> [**Slot-Guided Adaptation of Pre-trained Diffusion Models for Object-Centric Learning and Compositional Generation**](https://arxiv.org/abs/2501.15878),
> [Adil Kaan Akan](https://kaanakan.github.io),
> [Yücel Yemez](https://mysite.ku.edu.tr/yyemez/),
> *International Conference on Learning Representations (ICLR), 2025*

![Compositional editing](assets/editing.jpg)

<p align="center"><i>Compositional editing on COCO: SlotAdapt finds the objects in an image without labels, and can then remove, replace or add them.</i></p>

## Features

- **Object discovery without labels.** Slot attention groups frozen DINOv2 features into 7 slots, one per object or region.
- **A frozen Stable Diffusion as the decoder.** Small trained adapters bring the slots into the UNet, a register token
  replaces the text prompt, and a guidance loss aligns the slot masks with the adapters' attention.
- **Compositional editing.** Remove an object, or swap in one from another image, with a [diffusers pipeline](#quick-start).
- **Fast training.** COCO takes about 5 hours on 8 GPUs.

![Method](assets/method.png)

## Results

Unsupervised object discovery on COCO val2017 and PASCAL VOC 2012 val:

| | COCO FG-ARI | COCO mBO<sup>i</sup> | COCO mBO<sup>c</sup> | VOC FG-ARI | VOC mBO<sup>i</sup> | VOC mBO<sup>c</sup> |
|---|---|---|---|---|---|---|
| Paper | 41.4 | 35.1 | 39.2 | **29.6** | 51.5 | 51.9 |
| This code | **43.8** | **36.1** | **39.6** | 28.0 | **52.4** | **53.5** |

One model per dataset, each the best of three seeds. The training recipes are in [`configs/`](configs) and are tuned further
than the paper's, which are included as `*_iclr2025.yaml`.

![Segmentation](assets/segmentation.jpg)

<p align="center"><i>Object segmentation on COCO (left) and VOC (right).</i></p>

![Generation](assets/generation.jpg)

<p align="center"><i>Images reconstructed from their slots on COCO (left) and VOC (right). All figures are from the paper.</i></p>

## Requirements

```bash
git clone https://github.com/kaanakan/SlotAdapt && cd SlotAdapt
pip install -e .
```

Python 3.10+, PyTorch 2.7+ and an NVIDIA GPU with bfloat16. DINOv2 and Stable Diffusion are downloaded from Hugging Face on
first use, at fixed revisions.

## Quick start

The [pretrained models](#pretrained-models) are [diffusers](https://github.com/huggingface/diffusers) pipelines, downloaded from
Hugging Face on first use:

```python
import torch
from PIL import Image
from slotadapt import SlotAdaptPipeline

pipe = SlotAdaptPipeline.from_pretrained("kaanakan/slotadapt-coco")
photo, other = pipe.encode(Image.open("photo.jpg")), pipe.encode(Image.open("other.jpg"))

photo.masks                                          # [1, 448, 448]: which of the 7 slots owns each pixel
pipe(photo).images[0]                                # reconstruction
pipe(photo.remove(2)).images[0]                      # without the object in slot 2
pipe(photo.replace(2, other, 4)).images[0]           # with slot 4 of the other image in its place

pipe(photo, num_inference_steps=50, generator=torch.Generator("cuda").manual_seed(0))
```

Lists of images work too, and `pipe.scheduler` can be swapped as in any diffusers pipeline. There is no text prompt.

For one picture with the input, its slots, the reconstruction, one slot removed and one swapped:

```bash
python -m slotadapt.sample kaanakan/slotadapt-coco a.jpg b.jpg c.jpg --out grid.jpg
```

## Pretrained models

| Model | FG-ARI | mBO<sup>i</sup> | mBO<sup>c</sup> | Size | SHA-256 |
|---|---|---|---|---|---|
| [slotadapt-coco](https://huggingface.co/kaanakan/slotadapt-coco) | 43.79 | 36.12 | 39.57 | 467 MB | `8df954a8bcf3` |
| [slotadapt-voc](https://huggingface.co/kaanakan/slotadapt-voc) | 28.04 | 52.39 | 53.53 | 667 MB | `ae2cf83640c1` |

The files hold only the trained parts and their config. Use the COCO model for editing: the VOC model segments well, but its
generated images are blurry. The COCO weights are MIT; the VOC weights include modified Stable Diffusion 2.1 layers and are
under its OpenRAIL++ licence.

## Training

Prepare your copy of the dataset once, then train:

```bash
python -m slotadapt.data coco --root /path/to/coco --cache cache
torchrun --nproc_per_node 8 -m slotadapt.train configs/coco.yaml --cache cache --out runs/coco_s1 --seed 1
```

- **Resume** by running the same command again.
- **Fewer GPUs** give the same global batches and noise. If memory runs out, add `--accum 2` or `--accum 4`.
- The last checkpoint is scored at the end and written to `runs/coco_s1/model.safetensors`. Add `--eval-every 2500` to score during training.

| Config | Batch | Images | GPUs used | Time |
|---|---|---|---|---|
| `coco.yaml` | 512 | 16.6M | 8 × RTX PRO 6000 | about 5 h |
| `voc.yaml` | 480 | 27.6M | 8 × RTX PRO 6000 | about 7 h |

## Evaluation

```bash
python -m slotadapt.evaluate kaanakan/slotadapt-coco --cache cache
```

`fg_ari`, `mbo_i` and `mbo_c` follow the paper's evaluator exactly. The `corrected/*` numbers fix two of its quirks (batch
averaging, and objects that vanish when overlapping pixels are ignored) and differ by up to about 1 point, so do not
compare them with published results.

## How to Cite

Please cite the paper if you benefit from our paper or the repository:

```bibtex
@InProceedings{Akan2025ICLR,
    author    = {Akan, Adil Kaan and Yemez, Y\"{u}cel},
    title     = {Slot-Guided Adaptation of Pre-trained Diffusion Models for Object-Centric Learning and Compositional Generation},
    booktitle = {International Conference on Learning Representations},
    year      = {2025}
}
```

## Acknowledgments

We would like to thank the authors of [Latent Slot Diffusion](https://github.com/JindongJiang/latent-slot-diffusion) for making
their repository public; this repository contains code derived from it. It also builds on
[DINOv2](https://github.com/facebookresearch/dinov2), [Stable Diffusion](https://github.com/CompVis/stable-diffusion) and
[diffusers](https://github.com/huggingface/diffusers).
