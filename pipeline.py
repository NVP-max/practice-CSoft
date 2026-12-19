"""Полный пайплайн по одному изображению плана: модель -> маска -> геометрия -> JSON.

На вход подаётся только изображение. Эталонная маска не нужна.

CLI:
    python geometry/pipeline.py --image plan.png --out result/
    python geometry/pipeline.py --images folder/ --out result/      # папка картинок

Пишет в --out: <id>.json, <id>_mask.png (цветная маска исходного размера),
<id>_idx.png (индексная маска), <id>_viz.png (визуализация, если не --no-viz).

Интерфейс скрипта заказчика (scoring/check_script.py --predict):
    predict(image_path, ckpt=None) -> {"raw": маска сети, "vec": растр геометрии}
В зачёт идёт стадия vec.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "model"))
import geometry as G  # noqa: E402
import infer  # noqa: E402


def run(image_path, ckpt=None, fix=True):
    t0 = time.perf_counter()
    mask, probs = infer.predict_full(image_path, ckpt)
    t_model = time.perf_counter() - t0
    pid = Path(image_path).stem
    res = G.reconstruct(mask, probs, fix=fix, plan_id=Path(image_path).name, image_path=str(image_path))
    return mask, res, t_model


def predict(image_path, ckpt=None):
    raw, res, _ = run(image_path, ckpt)
    return {"raw": raw, "vec": res.vec}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None, help="по умолчанию weights/best.pt")
    ap.add_argument("--no-fix", action="store_true", help="не исправлять разрывы и двойные стены")
    ap.add_argument("--no-viz", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.image:
        paths = [Path(a.image)]
    else:
        paths = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    for p in paths:
        raw, res, t_model = run(p, a.ckpt, fix=not a.no_fix)
        res.json["metadata"]["source_mask_path"] = os.path.relpath(out / f"{p.stem}_idx.png")
        (out / f"{p.stem}.json").write_text(json.dumps(res.json, ensure_ascii=False, indent=1), encoding="utf-8")
        cv2.imwrite(str(out / f"{p.stem}_idx.png"), res.vec)
        cv2.imwrite(str(out / f"{p.stem}_mask.png"), G.colorize(res.vec)[:, :, ::-1])
        if not a.no_viz:
            import viz
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / f"{p.stem}_viz.png"), viz.draw(img, res, p.stem, "applied"))
        s = res.json["summary"]
        print(f"{p.name}: rooms {s['rooms']}, walls {s['walls']}, doors {s['doors']}, windows {s['windows']}, "
              f"fixes {len(res.applied)} | model {t_model:.2f}s, geometry {res.seconds:.2f}s")


if __name__ == "__main__":
    main()
