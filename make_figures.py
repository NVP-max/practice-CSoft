"""Картинки для отчёта: фрагмент вокруг места исправления.

Панели: план | эталон validation (только для показа) | геометрия до | после.
Эталонная маска в геометрию не передаётся.

    python geometry/make_figures.py --out report_figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import viz  # noqa: E402

# (plan_id, x, y, подпись). Координаты места взяты из out/fix_check.csv.
EXAMPLES = [
    ("high_quality_4021", 555, 1033, "1_gap_fixed_ok"),
    ("high_quality_architectural_9630", 73, 129, "2_two_gaps_fixed_ok"),
    ("high_quality_architectural_9639", 364, 537, "3_double_wall_merged_ok"),
    (None, None, None, "4_gap_with_opening_kept"),
    ("high_quality_architectural_6339", 330, 232, "5_FAIL_passage_closed"),
]


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (255, 255, 255), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def crop(img, cx, cy, half, k):
    H, W = img.shape[:2]
    x0, y0 = int(max(0, (cx - half) * k)), int(max(0, (cy - half) * k))
    x1, y1 = int(min(W, (cx + half) * k)), int(min(H, (cy + half) * k))
    return img[y0:y1, x0:x1]


def figure(pid, cx, cy, args, title):
    img = cv2.imread(str(Path(args.images) / f"{pid}.png"), cv2.IMREAD_COLOR)
    pred = cv2.imread(str(Path(args.preds) / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
    gt = cv2.imread(str(Path(args.gt) / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
    probs = np.load(Path(args.preds) / "probs" / f"{pid}.npz")["probs"]
    before = G.reconstruct(pred, probs, fix=False)
    after = G.reconstruct(pred, probs, fix=True)
    H, W = pred.shape
    k = max(1.0, 1400.0 / max(H, W))
    half = args.half
    gtc = G.colorize(np.where(gt == 255, 0, gt))[:, :, ::-1]
    gtc = cv2.resize(gtc, (int(W * k), int(H * k)), interpolation=cv2.INTER_NEAREST)
    plan = cv2.resize(img, (int(W * k), int(H * k)))
    b = viz.draw(img, before, "", "found")
    a = viz.draw(img, after, "", "applied")
    panels = [label(crop(plan, cx, cy, half, k).copy(), "plan"),
              label(crop(gtc, cx, cy, half, k).copy(), "ground truth (val, display only)"),
              label(crop(b, cx, cy, half, k).copy(), f"before: gaps {len(before.defects_found['gap'])}, "
                                                     f"doubles {len(before.defects_found['double'])}"),
              label(crop(a, cx, cy, half, k).copy(), f"after: fixed {len(after.applied)}")]
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
    row = np.hstack(panels)
    head = np.full((26, row.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{pid}  ({cx}, {cy})  {title}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
                cv2.LINE_AA)
    return np.vstack([head, row, viz.legend(row.shape[1])])


def find_opening_gap(args):
    """Первый план из списка с зазором, где стоит проём (разрывом не считается)."""
    for pid in Path(args.list).read_text().split():
        pred = cv2.imread(str(Path(args.preds) / f"{pid}.png"), cv2.IMREAD_UNCHANGED)
        r = G.reconstruct(pred, None, fix=False)
        for d in r.defects_found["gap_opening"]:
            if d.poly is not None:
                return pid, int(d.point[0]), int(d.point[1])
    raise SystemExit("нет зазоров с проёмами")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data/plans_dataset/val/images"))
    ap.add_argument("--gt", default=str(ROOT / "data/plans_dataset/val/masks"))
    ap.add_argument("--preds", default=str(ROOT / "preds/val"))
    ap.add_argument("--list", default=str(ROOT / "data/val_list.txt"))
    ap.add_argument("--out", default=str(ROOT / "report_figures"))
    ap.add_argument("--half", type=int, default=110, help="полуразмер фрагмента в пикселях плана")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for pid, x, y, name in EXAMPLES:
        if pid is None:
            pid, x, y = find_opening_gap(a)
        fig = figure(pid, x, y, a, name)
        cv2.imwrite(str(out / f"{name}.png"), fig)
        print(out / f"{name}.png", pid, x, y)


if __name__ == "__main__":
    main()
