"""Прогон геометрии по списку планов validation.

Для каждого плана берётся предсказанная маска (preds/<split>/<id>.png) и, если
есть, вероятности сети (preds/<split>/probs/<id>.npz). Строится геометрия без
исправления (before) и с исправлением (after).

Пишет:
  out/json/<id>.json          JSON геометрии (after — итоговый)
  out/json_before/<id>.json   JSON без исправления ошибок стен
  out/masks/color/<id>.png    цветная маска исходного размера (итоговая, после геометрии)
  out/masks/vec_before/<id>.png, out/masks/vec_after/<id>.png  индексные растры геометрии
  out/viz/<id>.png            визуализация до | после
  out/errors.csv              ошибки и время по планам
  out/eval_raw, out/eval_vec_before, out/eval_vec_after  отчёты скрипта заказчика (если задан --gt)

Пример:
    python geometry/run_all.py --list data/val_list.txt --preds preds/val \
        --images data/plans_dataset/val/images --gt data/plans_dataset/val/masks --out out
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import viz  # noqa: E402

FIX_KW: dict = {}
ARGS = None


def read_timing(preds: Path) -> dict[str, float]:
    t = {}
    f = preds / "timing.csv"
    if f.exists():
        for line in f.read_text().splitlines():
            k, v = line.split(",")
            t[k] = float(v)
    return t


def process(pid: str) -> dict:
    a = ARGS
    out = Path(a.out)
    t0 = time.perf_counter()
    mask_path = Path(a.preds) / f"{pid}.png"
    pred = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if pred is None:
        return {"plan_id": pid, "error": "no prediction"}
    if pred.ndim == 3:
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
    probs_path = Path(a.preds) / "probs" / f"{pid}.npz"
    probs = np.load(probs_path)["probs"] if probs_path.exists() else None
    image_path = Path(a.images) / f"{pid}.png" if a.images else None
    if image_path is not None and not image_path.exists():
        cand = list(Path(a.images).glob(pid + ".*"))
        image_path = cand[0] if cand else None
    rel = lambda p: os.path.relpath(p, ROOT) if p else ""  # noqa: E731

    before = G.reconstruct(pred, probs, fix=False, plan_id=pid, image_path=rel(image_path), mask_path=rel(mask_path))
    after = G.reconstruct(pred, probs, fix=True, plan_id=pid, image_path=rel(image_path), mask_path=rel(mask_path),
                          **FIX_KW)

    (out / "json" / f"{pid}.json").write_text(json.dumps(after.json, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "json_before" / f"{pid}.json").write_text(json.dumps(before.json, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    cv2.imwrite(str(out / "masks" / "vec_before" / f"{pid}.png"), before.vec)
    cv2.imwrite(str(out / "masks" / "vec_after" / f"{pid}.png"), after.vec)
    cv2.imwrite(str(out / "masks" / "color" / f"{pid}.png"), G.colorize(after.vec)[:, :, ::-1])
    if image_path is not None and not a.no_viz:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out / "viz" / f"{pid}.png"), viz.side_by_side(img, before, after, pid))

    def orphans(r):
        return sum(op.host is None for op in r.openings)

    return {
        "plan_id": pid,
        "rooms": len(after.rooms), "walls": len(after.walls),
        "doors": sum(o.kind == "door" for o in after.openings),
        "windows": sum(o.kind == "window" for o in after.openings),
        "gaps_before": len(before.defects_found["gap"]),
        "gaps_after": len(after.defects_after["gap"]),
        "gaps_with_opening_kept": len(before.defects_found["gap_opening"]),
        "doubles_before": len(before.defects_found["double"]),
        "doubles_after": len(after.defects_after["double"]),
        "openings_without_wall_before": orphans(before),
        "openings_without_wall_after": orphans(after),
        "openings_total": len(after.openings),
        "fixes_applied": len(after.applied),
        "geometry_sec": round(after.seconds, 3),
        "total_sec_incl_before_viz": round(time.perf_counter() - t0, 3),
    }


def init(args, fix_kw):
    global ARGS, FIX_KW
    ARGS, FIX_KW = args, fix_kw
    cv2.setNumThreads(1)


def run_scoring(gt: str, masks: Path, out: Path, ids: list[str]):
    split = out.parent / "_split.json"
    split.write_text(json.dumps({"val": [f"{i}.png" for i in ids]}), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scoring" / "check_script.py"), "--gt", gt, "--masks", str(masks),
           "--split", str(split), "--part", "val", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode not in (0, 2):
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit("скрипт оценки завершился с ошибкой")
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, help="txt: id планов по одному в строке")
    ap.add_argument("--preds", required=True, help="папка предсказанных масок <id>.png (+ probs/<id>.npz)")
    ap.add_argument("--images", help="папка изображений (для визуализаций и metadata)")
    ap.add_argument("--gt", help="эталонные маски validation — только для расчёта S скриптом заказчика")
    ap.add_argument("--out", default="out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--no-fix-gaps", action="store_true")
    ap.add_argument("--no-fix-doubles", action="store_true")
    ap.add_argument("--double-mode", default="max", choices=["outer", "max"],
                    help="толщина объединённой двойной стены: max — бо́льшая из двух (по умолчанию), outer — покрыть обе")
    ap.add_argument("--gap-gate", type=float, default=None,
                    help="закрывать разрыв, только если средняя вероятность стены в зазоре >= порога")
    a = ap.parse_args()
    ids = [s.strip() for s in Path(a.list).read_text().split() if s.strip()]
    if a.limit:
        ids = ids[:a.limit]
    out = Path(a.out)
    for d in ("json", "json_before", "masks/color", "masks/vec_before", "masks/vec_after", "viz"):
        (out / d).mkdir(parents=True, exist_ok=True)
    fix_kw = dict(fix_gaps_on=not a.no_fix_gaps, fix_doubles_on=not a.no_fix_doubles,
                  double_mode=a.double_mode, gap_gate=a.gap_gate)
    t0 = time.perf_counter()
    with Pool(a.workers, initializer=init, initargs=(a, fix_kw)) as pool:
        rows = pool.map(process, ids, chunksize=2)
    wall = time.perf_counter() - t0
    timing = read_timing(Path(a.preds))
    for r in rows:
        if r.get("plan_id") in timing:
            r["model_sec"] = timing[r["plan_id"]]
            r["pipeline_sec"] = round(timing[r["plan_id"]] + r.get("geometry_sec", 0), 3)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if "error" not in r]
    tot = {k: sum(r[k] for r in ok) for k in ("gaps_before", "gaps_after", "gaps_with_opening_kept", "doubles_before",
                                              "doubles_after", "openings_without_wall_before",
                                              "openings_without_wall_after", "openings_total", "fixes_applied")}
    summary = {"plans": len(ok), "errors": len(rows) - len(ok), "fix": fix_kw, **tot,
               "geometry_sec_median": float(np.median([r["geometry_sec"] for r in ok])),
               "geometry_sec_max": float(np.max([r["geometry_sec"] for r in ok])),
               "wall_clock_sec": round(wall, 1)}
    if timing:
        summary["model_sec_median"] = float(np.median([r["model_sec"] for r in ok if "model_sec" in r]))
    if a.gt:
        for name, folder in (("raw", Path(a.preds)), ("vec_before", out / "masks" / "vec_before"),
                             ("vec_after", out / "masks" / "vec_after")):
            rep = run_scoring(a.gt, folder, out / f"eval_{name}", ids)
            st = next(s for s in rep["stages"] if s["final"])
            summary[f"S_{name}"] = round(rep["S"], 3)
            summary[f"metrics_{name}"] = {k: round(v, 4) for k, v in st.items() if isinstance(v, float)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
