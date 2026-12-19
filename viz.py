"""Визуализация восстановленной геометрии поверх плана."""
from __future__ import annotations

import cv2
import numpy as np

from geometry import Result

# BGR
C_ROOM = (230, 200, 60)
C_WALL = (40, 40, 40)
C_AXIS = (0, 140, 255)
C_DOOR = (128, 0, 128)
C_WINDOW = (0, 170, 0)
C_GAP_FIX = (0, 0, 255)        # исправленный разрыв — красный
C_DOUBLE_FIX = (255, 0, 255)   # объединённая двойная стена — малиновый
C_GAP_OPEN = (0, 200, 255)     # зазор с проёмом (не закрывали) — жёлто-оранжевый
C_ORPHAN = (255, 0, 0)         # проём без стены — синий


def draw(image_bgr: np.ndarray, res: Result, title: str = "", show_defects: str = "found") -> np.ndarray:
    """show_defects: found — найденные ошибки (до), applied — исправленные места (после)."""
    H, W = image_bgr.shape[:2]
    k = max(1.0, 1400.0 / max(H, W))   # мелкие планы увеличиваем для читаемости
    img = cv2.resize(image_bgr, (int(W * k), int(H * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    base = (0.45 * img + 0.55 * 255).astype(np.uint8)
    over = base.copy()

    def P(poly):
        return np.round(np.asarray(poly, float) * k).astype(np.int32)

    for r in res.rooms:
        cv2.fillPoly(over, [P(r["poly"])], C_ROOM)
    out = cv2.addWeighted(over, 0.35, base, 0.65, 0)
    for r in res.rooms:
        cv2.polylines(out, [P(r["poly"])], True, (160, 120, 0), 1, cv2.LINE_AA)
    for w in res.walls:
        cv2.polylines(out, [P(w.body(0.5 * w.joined[0], 0.5 * w.joined[1]))], True, C_WALL, 1, cv2.LINE_AA)
    for so in res.solids:
        cv2.fillPoly(out, [P(so["poly"])], (120, 120, 120))
    for w in res.walls:
        cv2.line(out, tuple(P(w.p0)), tuple(P(w.p1)), C_AXIS, 2, cv2.LINE_AA)
        for e, p in enumerate((w.p0, w.p1)):
            cv2.circle(out, tuple(P(p)), 3, C_AXIS if w.joined[e] else (0, 0, 0), -1)
    for op in res.openings:
        col = C_DOOR if op.kind == "door" else C_WINDOW
        cv2.fillPoly(out, [P(op.poly)], col)
        if op.host is None:
            c = tuple(P(op.center))
            cv2.circle(out, c, int(10 * max(1, k / 2)), C_ORPHAN, 2, cv2.LINE_AA)
    if show_defects == "found":
        marks = [(d, C_GAP_FIX) for d in res.defects_found["gap"]] + \
                [(d, C_GAP_OPEN) for d in res.defects_found["gap_opening"]] + \
                [(d, C_DOUBLE_FIX) for d in res.defects_found["double"]]
    else:
        marks = [(d, C_GAP_FIX if d.kind == "gap" else C_DOUBLE_FIX) for d in res.applied] + \
                [(d, C_GAP_OPEN) for d in res.defects_found["gap_opening"]]
    for d, col in marks:
        if d.poly is not None:
            cv2.polylines(out, [P(d.poly)], True, col, 2, cv2.LINE_AA)
        cv2.circle(out, tuple(P(d.point)), int(12 * max(1, k / 2)), col, 2, cv2.LINE_AA)
    if title:
        cv2.rectangle(out, (0, 0), (out.shape[1], 26), (255, 255, 255), -1)
        cv2.putText(out, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def legend(width: int) -> np.ndarray:
    items = [("room", C_ROOM), ("wall axis", C_AXIS), ("door", C_DOOR), ("window", C_WINDOW),
             ("gap (found/fixed)", C_GAP_FIX), ("double wall", C_DOUBLE_FIX),
             ("gap with opening (kept)", C_GAP_OPEN), ("opening w/o wall", C_ORPHAN)]
    bar = np.full((30, width, 3), 255, np.uint8)
    x = 6
    for name, col in items:
        cv2.rectangle(bar, (x, 8), (x + 14, 22), col, -1)
        cv2.putText(bar, name, (x + 18, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        x += 24 + 9 * len(name)
    return bar


def side_by_side(image_bgr, before: Result, after: Result, title: str) -> np.ndarray:
    a = draw(image_bgr, before, f"{title} | before: gaps {len(before.defects_found['gap'])}, "
                                f"doubles {len(before.defects_found['double'])}", "found")
    b = draw(image_bgr, after, f"after: fixed {len(after.applied)}, gaps left {len(after.defects_after['gap'])}, "
                               f"doubles left {len(after.defects_after['double'])}", "applied")
    sep = np.full((a.shape[0], 8, 3), 255, np.uint8)
    row = np.hstack([a, sep, b])
    return np.vstack([row, legend(row.shape[1])])
