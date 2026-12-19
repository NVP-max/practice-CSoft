"""Инференс дообученной CubiCasa5K (best.pt коллеги) на одном изображении плана.

Повторяет predict() из ноутбука cubicasa_full_vs_extraction.ipynb:
длинная сторона до 1024 (LANCZOS), нормировка x/127.5-1, паддинг до кратного 64
значением 1, argmax по 5 логитам, маска возвращается к исходному размеру
ближайшим соседом. Дополнительно отдаём softmax-вероятности в разрешении сети
(нужны для поля confidence в JSON).

Запуск на папке:
    python model/infer.py --images data/plans_dataset/val/images --out preds/val --ckpt weights/best.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "cubicasa5k"))
from floortrans.models.hg_furukawa_original import hg_furukawa_original  # noqa: E402

DEFAULT_CKPT = ROOT / "weights" / "best.pt"
MAX_SIDE = 1024
_MODELS: dict[str, nn.Module] = {}


def build_model() -> nn.Module:
    net = hg_furukawa_original(44)
    net.conv4_ = nn.Conv2d(256, 5, kernel_size=1)
    net.upsample = nn.ConvTranspose2d(5, 5, kernel_size=4, stride=4)
    net.sigmoid = nn.Identity()
    return net


def load_model(ckpt: str | Path | None = None) -> nn.Module:
    ckpt = str(ckpt or DEFAULT_CKPT)
    if ckpt not in _MODELS:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = build_model()
        net.load_state_dict(state["model"] if "model" in state else state, strict=True)
        _MODELS[ckpt] = net.eval()
    return _MODELS[ckpt]


@torch.inference_mode()
def predict_full(image_path, ckpt=None):
    """-> (mask uint8 HxW исходного размера, probs float16 5xhxw в разрешении сети)."""
    net = load_model(ckpt)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    original_size = image.size
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    w, h = image.size
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1
    x = F.pad(x, (0, -w % 64, 0, -h % 64), value=1)
    logits = net(x)[0, :, :h, :w]
    probs = logits.softmax(0)
    small = logits.argmax(0).byte().numpy()
    mask = np.array(Image.fromarray(small).resize(original_size, Image.Resampling.NEAREST))
    return mask, probs.half().numpy()


def predict(image_path, ckpt=None):
    """Интерфейс скрипта заказчика: индексная маска 0..4 исходного размера."""
    return predict_full(image_path, ckpt)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--list", help="txt со списком id (без расширения); по умолчанию все картинки")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    (out / "probs").mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if a.list:
        keep = {s.strip() for s in Path(a.list).read_text().split() if s.strip()}
        paths = [p for p in paths if p.stem in keep]
    if a.limit:
        paths = paths[:a.limit]
    log = open(out / "timing.csv", "a", encoding="utf-8")
    for i, p in enumerate(paths, 1):
        if (out / f"{p.stem}.png").exists():
            continue
        t0 = time.perf_counter()
        mask, probs = predict_full(p, a.ckpt)
        dt = time.perf_counter() - t0
        Image.fromarray(mask).save(out / f"{p.stem}.png")
        np.savez_compressed(out / "probs" / f"{p.stem}.npz",
                            probs=(probs.astype(np.float32) * 255).round().astype(np.uint8))
        log.write(f"{p.stem},{dt:.3f}\n")
        log.flush()
        print(f"[{i}/{len(paths)}] {p.stem} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
