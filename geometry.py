"""Восстановление геометрии плана по индексной (или цветной) маске сегментации.

Вход: маска 0 фон, 1 помещение, 2 стена, 3 дверь, 4 окно (или цветная маска
в палитре заказчика). Опционально softmax-вероятности сети для confidence.
Выход: JSON по спецификации task/json_format.docx (+ согласованные поля
walls[].axis и walls[].thickness_px), растеризованная геометрия (стадия vec
для скрипта оценки) и список найденных/исправленных ошибок.

Координаты — пиксели исходного изображения, x вправо, y вниз.

Этапы:
  1. Стены: тело стены = стена ∪ дверь ∪ окно (проём лежит в стене).
     Морфологическое открытие горизонтальной/вертикальной линией выделяет
     прямолинейные участки; по столбцам (строкам) ищутся пробеги пикселей и
     связываются в треки — каждый трек становится отрезком оси с толщиной.
     Остатки (наклонные стены, короткие куски) описываются minAreaRect.
  2. Дедупликация: коллинеарные отрезки, которые перекрываются или
     соединены пикселями стены, и параллельные отрезки с перекрывающимися
     телами объединяются.
  3. Узлы: концы осей притягиваются к пересечению с осью соседней стены,
     если конец лежит в теле этой стены (обычные T- и L-примыкания).
  4. Ошибки (дополнительное задание заказчика):
     - разрыв: свободный конец стены ближе 2·t к другой стене, но не соединён;
       зазор с дверью/окном разрывом не считается;
     - двойная стена: параллельные стены с зазором между гранями меньше
       толщины и перекрытием по длине > 50 %.
     При fix=True разрывы закрываются продлением до пересечения (или
     соединением концов), двойные стены сливаются в одну с общей осью.
  5. Помещения: компоненты класса «помещение» за вычетом тел стен и проёмов;
     внешний контур, упрощённый Дугласом–Пейкером, — по внутренним граням стен.
  6. Проёмы: компоненты дверей и окон; хост — ближайшая параллельная стена,
     в теле которой лежит центр проёма. Иначе host_wall_id = null
     («проём без стены»).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

BG, ROOM, WALL, DOOR, WINDOW = range(5)
IGNORE = 255
PALETTE = np.array([[0, 0, 0], [0, 255, 255], [255, 255, 0], [128, 0, 128], [0, 255, 0]], np.uint8)  # RGB


# ----------------------------------------------------------------------------- utils

def to_index(mask: np.ndarray) -> np.ndarray:
    """Индексная маска 0..4 из индексной или цветной (RGB) маски в палитре заказчика."""
    if mask.ndim == 2:
        m = mask.astype(np.uint8).copy()
        m[m > 4] = BG
        return m
    rgb = mask[:, :, :3].astype(np.int32)
    d = ((rgb[:, :, None, :] - PALETTE[None, None].astype(np.int32)) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


def colorize(index_mask: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(index_mask, 0, 4)]


def _runs_1d_columns(m: np.ndarray):
    """Пробеги True по столбцам. -> (col, y0, y1_exclusive), отсортировано по col, y0."""
    pad = np.zeros((m.shape[0] + 2, m.shape[1]), np.int8)
    pad[1:-1] = m
    d = np.diff(pad, axis=0)
    sx, sy = np.nonzero(d.T == 1)
    ex, ey = np.nonzero(d.T == -1)
    return sx, sy, ey


def fill_convex(m: np.ndarray, poly, value=1) -> None:
    """Заливает выпуклый многоугольник в непрерывных координатах (пиксель i = [i, i+1)).

    Пиксель закрашивается, если его центр (i+0.5) внутри. cv2.fillPoly
    захватывает граничные пиксели и утолщает тонкие стены на 1-2 px.
    """
    p = np.asarray(poly, float).reshape(-1, 2)
    H, W = m.shape[:2]
    x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int), [W, H])
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1) + 0.5
    ys = np.arange(y0, y1) + 0.5
    X, Y = np.meshgrid(xs, ys)
    inside = np.ones(X.shape, bool)
    area2 = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))
    sgn = 1.0 if area2 >= 0 else -1.0
    for i in range(len(p)):
        ax, ay = p[i]
        bx, by = p[(i + 1) % len(p)]
        inside &= sgn * ((bx - ax) * (Y - ay) - (by - ay) * (X - ax)) >= 0
    m[y0:y1, x0:x1][inside] = value


def _bbox(points) -> dict:
    pts = np.asarray(points, float).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    return {"x": int(x0), "y": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}


# ----------------------------------------------------------------------------- walls

@dataclass
class Wall:
    p0: np.ndarray            # конец оси (x, y)
    p1: np.ndarray
    t: float                  # толщина
    joined: list = field(default_factory=lambda: [0.0, 0.0])  # толщина стены, к которой примыкает конец (0 — свободный)
    src: str = "axis"         # axis | rect | merged | double | gapfix
    id: str = ""
    fixed: bool = False       # участвовала в исправлении

    @property
    def vec(self):
        return self.p1 - self.p0

    @property
    def length(self) -> float:
        return float(np.hypot(*self.vec))

    @property
    def dir(self):
        L = self.length
        return self.vec / L if L > 1e-9 else np.array([1.0, 0.0])

    @property
    def normal(self):
        d = self.dir
        return np.array([-d[1], d[0]])

    def angle(self) -> float:
        """Угол оси в [0, 180)."""
        return math.degrees(math.atan2(self.vec[1], self.vec[0])) % 180.0

    def body(self, extend0: float = 0.0, extend1: float = 0.0, pad: float = 0.0) -> np.ndarray:
        """Прямоугольник тела стены (4x2)."""
        d, n = self.dir, self.normal
        a = self.p0 - d * extend0
        b = self.p1 + d * extend1
        h = self.t / 2 + pad
        return np.array([a + n * h, b + n * h, b - n * h, a - n * h])

    def raster_body(self, half_other: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        return self.body(half_other[0], half_other[1])


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def estimate_thickness(body: np.ndarray) -> float:
    """Типичная толщина стены: медиана длин пробегов по строкам и столбцам.

    Поперёк стены пробегов много и они короткие, вдоль — мало, поэтому медиана
    по числу пробегов близка к толщине.
    """
    _, y0, y1 = _runs_1d_columns(body)
    _, x0, x1 = _runs_1d_columns(body.T)
    lens = np.concatenate([y1 - y0, x1 - x0])
    if lens.size == 0:
        return 0.0
    return float(np.median(lens))


def _track_runs(m: np.ndarray, t0: float, min_len: float):
    """Связывает пробеги по столбцам в горизонтальные треки -> [(x0, x1, yc, t)]."""
    cols, ys, ye = _runs_1d_columns(m)
    if cols.size == 0:
        return []
    active: list[dict] = []
    done: list[dict] = []
    i = 0
    n = cols.size
    while i < n:
        x = cols[i]
        j = i
        while j < n and cols[j] == x:
            j += 1
        runs = [(int(ys[k]), int(ye[k])) for k in range(i, j)]
        still = []
        used = set()
        for tr in active:
            if tr["x1"] != x - 1:
                done.append(tr)
                continue
            best = None
            for r_i, (a, b) in enumerate(runs):
                if r_i in used:
                    continue
                c = (a + b) / 2.0
                L = b - a
                tol_c = max(1.5, 0.35 * tr["t"])
                if abs(c - tr["c"]) <= tol_c and abs(L - tr["t"]) <= max(2.0, 0.6 * tr["t"]):
                    best = r_i if best is None or abs(c - tr["c"]) < abs((runs[best][0] + runs[best][1]) / 2 - tr["c"]) else best
            if best is None:
                done.append(tr)
                continue
            used.add(best)
            a, b = runs[best]
            tr["x1"] = x
            tr["cs"].append((a + b) / 2.0)
            tr["ls"].append(b - a)
            k = len(tr["cs"])
            # скользящие медианы по последним столбцам
            tail = tr["cs"][-25:]
            tr["c"] = float(np.median(tail))
            tr["t"] = float(np.median(tr["ls"][-25:]))
            still.append(tr)
        for r_i, (a, b) in enumerate(runs):
            if r_i not in used:
                still.append({"x0": x, "x1": x, "cs": [(a + b) / 2.0], "ls": [b - a],
                              "c": (a + b) / 2.0, "t": float(b - a)})
        active = still
        i = j
    done.extend(active)
    out = []
    for tr in done:
        length = tr["x1"] - tr["x0"] + 1
        t = float(np.median(tr["ls"]))
        if length < min_len or length < 1.5 * t:
            continue
        out.append((tr["x0"], tr["x1"] + 1, float(np.median(tr["cs"])), t))
    return out


def extract_walls(body: np.ndarray, t0: float, solids: list | None = None) -> list[Wall]:
    """Отрезки осей стен из бинарной маски тела стен.

    Толстые или рыхлые остатки (не похожие на отрезок стены) складываются в solids
    как полигоны массивов стены: колонны, шахты, залитые области.
    """
    L = int(max(round(2.5 * t0), 8))
    min_len = max(L, 2 * t0)
    u8 = body.astype(np.uint8)
    h_mask = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) > 0
    v_mask = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8)) > 0
    walls: list[Wall] = []
    for x0, x1, yc, t in _track_runs(h_mask, t0, min_len):
        walls.append(Wall(np.array([x0, yc]), np.array([x1, yc]), t))
    for y0, y1, xc, t in _track_runs(v_mask.T, t0, min_len):
        walls.append(Wall(np.array([xc, y0]), np.array([xc, y1]), t))

    # Остатки: наклонные стены и куски, не покрытые прямолинейными участками.
    covered = np.zeros(body.shape, np.uint8)
    for w in walls:
        fill_convex(covered, w.body(pad=1.5), 1)
    rest = body & (covered == 0)
    rest = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < max(2.0 * t0 * t0, 30):
            continue
        ys, xs = np.nonzero(lab == k)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        if rw < rh:
            rw, rh, ang = rh, rw, ang + 90.0
        fill = st[k, cv2.CC_STAT_AREA] / max(rw * rh, 1.0)
        if rw < 1.5 * t0 or rh > 2.5 * t0 or fill < 0.5:
            if solids is not None:
                x, y, w_, h_ = st[k, :4]
                sub = np.pad((lab[y:y + h_, x:x + w_] == k).astype(np.uint8), 1)
                cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c = max(cnts, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + np.array([x - 1, y - 1])
                if len(c) >= 3:
                    solids.append({"poly": c.astype(int), "pixels_box": (x, y, w_, h_),
                                   "pixels": lab[y:y + h_, x:x + w_] == k})
            continue
        d = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        c = np.array([cx, cy])
        walls.append(Wall(c - d * rw / 2, c + d * rw / 2, max(rh, 1.0), src="rect"))
    return walls


def _proj(w: Wall, p) -> float:
    return float(np.dot(np.asarray(p) - w.p0, w.dir))


def _offset(w: Wall, p) -> float:
    return float(np.dot(np.asarray(p) - w.p0, w.normal))


def _merge_two(a: Wall, b: Wall, t: float | None = None, src="merged", union: bool = False) -> Wall:
    """Объединение двух почти параллельных стен.

    union=False: общая ось — среднее смещение, взвешенное длиной, толщина средняя.
    union=True: тело объединения покрывает оба тела (по нормали от min до max граней).
    """
    d, n = a.dir, a.normal
    pts = [a.p0, a.p1, b.p0, b.p1]
    s = [float(np.dot(p - a.p0, d)) for p in pts]
    la, lb = a.length, b.length
    off_b = (_offset(a, b.p0) + _offset(a, b.p1)) / 2
    if union:
        lo = min(-a.t / 2, off_b - b.t / 2)
        hi = max(a.t / 2, off_b + b.t / 2)
        off, t = (lo + hi) / 2, hi - lo
    else:
        off = off_b * lb / max(la + lb, 1e-9)
        if t is None:
            t = (a.t * la + b.t * lb) / max(la + lb, 1e-9)
    base = a.p0 + n * off
    s0, s1 = min(s), max(s)
    w = Wall(base + d * s0, base + d * s1, t, src=src)
    w.fixed = a.fixed or b.fixed
    ends = [(a.p0, a.joined[0]), (a.p1, a.joined[1]), (b.p0, b.joined[0]), (b.p1, b.joined[1])]
    for k, pm in enumerate((w.p0, w.p1)):
        near = min(ends, key=lambda e: np.hypot(*(e[0] - pm)))
        w.joined[k] = near[1] if np.hypot(*(near[0] - pm)) <= max(a.t, b.t) else 0.0
    return w


def _interval_overlap(a: Wall, b: Wall) -> tuple[float, float]:
    """(перекрытие вдоль оси a, зазор вдоль оси a; зазор<0 если перекрываются)."""
    s = sorted([_proj(a, b.p0), _proj(a, b.p1)])
    lo, hi = max(0.0, s[0]), min(a.length, s[1])
    overlap = hi - lo
    gap = max(s[0] - a.length, -s[1], 0.0) if overlap <= 0 else -overlap
    return max(overlap, 0.0), gap


def _filled_fraction(body: np.ndarray, poly: np.ndarray) -> float:
    m = np.zeros(body.shape, np.uint8)
    fill_convex(m, poly, 1)
    area = int(m.sum())
    if area == 0:
        return 1.0
    return float((body & (m > 0)).sum()) / area


def dedupe_walls(walls: list[Wall], body: np.ndarray, ang_tol=5.0) -> list[Wall]:
    """Склеивает дубли: коллинеарные смежные куски и параллельные с перекрывающимися телами."""
    walls = [w for w in walls if w.length > 0.5]
    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            a = walls[i]
            for j in range(i + 1, len(walls)):
                b = walls[j]
                if _angle_diff(a.angle(), b.angle()) > ang_tol:
                    continue
                off = abs((_offset(a, b.p0) + _offset(a, b.p1)) / 2)
                overlap, gap = _interval_overlap(a, b)
                tmax = max(a.t, b.t)
                same_line = off <= 0.5 * tmax
                bodies_overlap = off < 0.5 * (a.t + b.t)
                merge = False
                if same_line and gap <= max(2.0, 0.25 * tmax):
                    merge = True
                elif same_line and gap <= 6 * tmax:
                    # коллинеарные куски, зазор между которыми закрашен стеной
                    s_end = sorted([(_proj(a, b.p0)), (_proj(a, b.p1))])
                    lo, hi = (a.length, s_end[0]) if s_end[0] > a.length else (s_end[1], 0.0)
                    if hi > lo:
                        seg = Wall(a.p0 + a.dir * lo, a.p0 + a.dir * hi, min(a.t, b.t))
                        merge = _filled_fraction(body, seg.body()) >= 0.7
                elif bodies_overlap and overlap > 0.3 * min(a.length, b.length):
                    merge = True
                if merge:
                    m = _merge_two(a, b, union=bodies_overlap and not same_line)
                    walls[i] = m
                    walls.pop(j)
                    changed = True
                    break
            if changed:
                break
    return walls


def _line_intersection(a: Wall, b: Wall):
    d1, d2 = a.dir, b.dir
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    r = b.p0 - a.p0
    s = (r[0] * d2[1] - r[1] * d2[0]) / den
    return a.p0 + d1 * s


def _point_in_body(p, w: Wall, pad: float, extend: float = 0.0) -> bool:
    s = _proj(w, p)
    o = abs(_offset(w, p))
    return -extend - pad <= s <= w.length + extend + pad and o <= w.t / 2 + pad


def _dist_to_body(p, w: Wall) -> float:
    s = _proj(w, p)
    o = abs(_offset(w, p))
    ds = max(-s, s - w.length, 0.0)
    do = max(o - w.t / 2, 0.0)
    return float(math.hypot(ds, do))


def snap_junctions(walls: list[Wall], tol: float) -> None:
    """Притягивает концы осей к пересечению с осью стены, в теле которой они лежат."""
    for a in walls:
        for e in (0, 1):
            p = a.p0 if e == 0 else a.p1
            best = None
            for b in walls:
                if b is a or _angle_diff(a.angle(), b.angle()) < 20:
                    continue
                if not _point_in_body(p, b, pad=tol, extend=0.5 * a.t):
                    continue
                q = _line_intersection(a, b)
                if q is None:
                    continue
                dist = float(np.hypot(*(q - p)))
                if dist > 0.5 * b.t + 0.5 * a.t + tol:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, q, b)
            if best is not None:
                q, b = best[1], best[2]
                # не даём оси вывернуться: новый конец должен оставаться по ту же сторону
                other = a.p1 if e == 0 else a.p0
                if np.dot(q - other, p - other) <= 0:
                    continue
                if e == 0:
                    a.p0 = q.astype(float)
                else:
                    a.p1 = q.astype(float)
                a.joined[e] = b.t
                # конец b, если он тоже свободен и лежит рядом с узлом, притянем
                for eb in (0, 1):
                    pb = b.p0 if eb == 0 else b.p1
                    if not b.joined[eb] and np.hypot(*(pb - q)) <= 0.5 * a.t + 0.5 * b.t + tol and _point_in_body(pb, a, pad=tol, extend=0.5 * b.t + tol):
                        ob = b.p1 if eb == 0 else b.p0
                        if np.dot(q - ob, pb - ob) > 0:
                            if eb == 0:
                                b.p0 = q.astype(float)
                            else:
                                b.p1 = q.astype(float)
                            b.joined[eb] = a.t
    # концы, лежащие в теле другой стены, но без пересечения (параллельные стыки)
    for a in walls:
        for e in (0, 1):
            if a.joined[e]:
                continue
            p = a.p0 if e == 0 else a.p1
            for b in walls:
                if b is not a and _dist_to_body(p, b) <= tol:
                    a.joined[e] = 1e-3  # примыкает без пересечения осей: тело не продлеваем
                    break


# ----------------------------------------------------------------------------- errors

@dataclass
class Defect:
    kind: str                 # gap | gap_opening | double
    walls: list
    point: tuple
    fixed: bool = False
    poly: list | None = None  # область исправления для визуализации


def _opening_in_region(mask: np.ndarray, poly: np.ndarray, min_px: int) -> bool:
    m = np.zeros(mask.shape, np.uint8)
    fill_convex(m, poly, 1)
    sel = m > 0
    return int(((mask == DOOR) | (mask == WINDOW))[sel].sum()) >= min_px


def find_gaps(walls: list[Wall], mask: np.ndarray, tol: float):
    """Свободные концы ближе 2·t к другой стене. -> список (Defect, план исправления)."""
    out = []
    seen = set()
    for ai, a in enumerate(walls):
        for e in (0, 1):
            if a.joined[e]:
                continue
            p = a.p0 if e == 0 else a.p1
            out_dir = -a.dir if e == 0 else a.dir
            limit = 2.0 * a.t
            best = None
            for bi, b in enumerate(walls):
                if bi == ai:
                    continue
                dist = _dist_to_body(p, b)
                if dist <= tol or dist > limit:
                    continue
                plan = None
                if _angle_diff(a.angle(), b.angle()) >= 20:
                    q = _line_intersection(a, b)
                    if q is not None:
                        ahead = float(np.dot(q - p, out_dir))
                        sb = _proj(b, q)
                        ext_b = 0.0
                        if sb < 0:
                            ext_b = -sb
                        elif sb > b.length:
                            ext_b = sb - b.length
                        if -tol <= ahead <= limit + 0.5 * b.t and ext_b <= limit:
                            plan = ("extend", q, ext_b)
                else:
                    off = abs((_offset(a, b.p0) + _offset(a, b.p1)) / 2)
                    if off <= 0.5 * max(a.t, b.t):
                        ends = [b.p0, b.p1]
                        k = int(np.argmin([np.hypot(*(q - p)) for q in ends]))
                        q = ends[k]
                        if float(np.dot(q - p, out_dir)) > 0 and np.hypot(*(q - p)) <= limit + tol:
                            plan = ("connect", q, 0.0)
                if plan is not None and (best is None or dist < best[0]):
                    best = (dist, bi, plan)
            if best is None:
                continue
            _, bi, plan = best
            key = (min(ai, bi), max(ai, bi), plan[0])
            if plan[0] == "connect" and key in seen:
                continue
            seen.add(key)
            q = plan[1]
            region = Wall(p.copy(), np.asarray(q, float).copy(), a.t).body()
            min_px = max(3, int(0.1 * a.t * a.t))
            kind = "gap_opening" if _opening_in_region(mask, region, min_px) else "gap"
            out.append((Defect(kind, [ai, bi], (float(p[0]), float(p[1])), poly=region.tolist()), (ai, e, bi, plan)))
    return out


def find_doubles(walls: list[Wall], ang_tol=5.0):
    out = []
    for i, a in enumerate(walls):
        for j in range(i + 1, len(walls)):
            b = walls[j]
            if _angle_diff(a.angle(), b.angle()) > ang_tol:
                continue
            off = abs((_offset(a, b.p0) + _offset(a, b.p1)) / 2)
            gap = off - 0.5 * (a.t + b.t)
            if max(a.t, b.t) > 2.0 * min(a.t, b.t):
                continue  # толщины несопоставимы: это не одна стена, распознанная дважды
            if not (0 < gap < min(a.t, b.t)):
                continue
            overlap, _ = _interval_overlap(a, b)
            # перекрытие > 50 % длины каждой из двух стен: короткий выступ или колонна
            # рядом с длинной стеной двойной стеной не считается
            if overlap > 0.5 * max(a.length, b.length):
                mid = (a.p0 + a.p1 + b.p0 + b.p1) / 4
                out.append(Defect("double", [i, j], (float(mid[0]), float(mid[1]))))
    return out


def fix_gaps(walls: list[Wall], gaps) -> list[Defect]:
    applied = []
    remove = set()
    touched, merged = set(), set()
    for d, (ai, e, bi, plan) in gaps:
        if d.kind != "gap" or ai in remove or bi in remove:
            continue
        # после слияния индексы и концы стены устарели — такие разрывы ждут повторного поиска
        if ai in merged or bi in merged:
            continue
        if plan[0] == "connect":
            if ai in touched or bi in touched:
                continue
            merged.update((ai, bi))
        touched.update((ai, bi))
        a, b = walls[ai], walls[bi]
        kind, q, ext_b = plan
        q = np.asarray(q, float)
        if kind == "extend":
            if e == 0:
                a.p0 = q.copy()
            else:
                a.p1 = q.copy()
            a.joined[e] = b.t
            a.fixed = True
            if ext_b > 0:
                sb = _proj(b, q)
                if sb < 0:
                    b.p0 = q.copy()
                    b.joined[0] = a.t
                else:
                    b.p1 = q.copy()
                    b.joined[1] = a.t
                b.fixed = True
        else:  # connect: сливаем коллинеарные куски в одну стену
            m = _merge_two(a, b, src="gapfix")
            m.fixed = True
            walls[ai] = m
            remove.add(bi)
        d.fixed = True
        applied.append(d)
    for bi in sorted(remove, reverse=True):
        walls.pop(bi)
    return applied


def fix_doubles(walls: list[Wall], doubles, mode="max") -> list[Defect]:
    applied = []
    remove = set()
    used = set()
    for d in doubles:
        i, j = d.walls
        # стена участвует не больше чем в одном слиянии, иначе слияния цепляются
        # друг за друга и раздувают тело на соседние стены
        if i in used or j in used:
            continue
        used.update((i, j))
        a, b = walls[i], walls[j]
        if mode == "outer":
            m = _merge_two(a, b, src="double", union=True)
        else:
            m = _merge_two(a, b, t=max(a.t, b.t), src="double")
        m.fixed = True
        d.poly = m.body().tolist()
        walls[i] = m
        remove.add(j)
        d.fixed = True
        applied.append(d)
    for j in sorted(remove, reverse=True):
        walls.pop(j)
    return applied


# ----------------------------------------------------------------------------- openings / rooms

@dataclass
class Opening:
    kind: str                 # door | window
    center: np.ndarray
    width: float
    host: int | None          # индекс стены
    poly: np.ndarray          # 4x2 прямоугольник проёма
    comp: np.ndarray          # bool-маска компоненты (обрезанная bbox) — для confidence
    comp_box: tuple
    id: str = ""
    opening_kind: str = "unknown"


def extract_openings(mask: np.ndarray, walls: list[Wall], min_area: int, tol: float) -> list[Opening]:
    out = []
    for cls, name in ((DOOR, "door"), (WINDOW, "window")):
        n, lab, st, _ = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < min_area:
                continue
            x, y, w, h = st[k, :4]
            sub = lab[y:y + h, x:x + w] == k
            ys, xs = np.nonzero(sub)
            pts = np.column_stack([xs + x, ys + y]).astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
            if rw < rh:
                rw, rh, ang = rh, rw, ang + 90.0
            c = np.array([cx, cy])
            oang = ang % 180.0
            best = None
            for wi, wl in enumerate(walls):
                ad = _angle_diff(oang, wl.angle())
                if ad > 30 and rw > 1.3 * rh:
                    continue
                dist = _dist_to_body(c, wl)
                if dist > max(tol, 0.5 * wl.t):
                    continue
                score = dist + 0.05 * ad
                if best is None or score < best[0]:
                    best = (score, wi)
            if best is not None:
                wl = walls[best[1]]
                s = np.dot(pts - wl.p0, wl.dir)
                s0, s1 = float(s.min()), float(s.max()) + 1.0
                s_c = (s0 + s1) / 2
                width = s1 - s0
                center = wl.p0 + wl.dir * s_c + wl.normal * 0.0
                # центр — на оси стены
                center = wl.p0 + wl.dir * s_c
                d, nrm = wl.dir, wl.normal
                hw, ht = width / 2, wl.t / 2
                poly = np.array([center - d * hw + nrm * ht, center + d * hw + nrm * ht,
                                 center + d * hw - nrm * ht, center - d * hw - nrm * ht])
                out.append(Opening(name, center, width, best[1], poly, sub, (x, y, w, h)))
            else:
                box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
                out.append(Opening(name, c, float(rw), None, box, sub, (x, y, w, h)))
    return out


def classify_opening_sides(op: Opening, walls: list[Wall], mask: np.ndarray) -> str:
    """external — одна сторона снаружи (фон); internal — обе стороны помещения; иначе unknown."""
    if op.host is None:
        return "unknown"
    wl = walls[op.host]
    H, W = mask.shape
    sides = []
    for sgn in (1, -1):
        label = None
        for step in np.arange(wl.t / 2 + 1, wl.t / 2 + 3 * wl.t + 2, 1.0):
            votes = []
            for f in (-0.25, 0.0, 0.25):
                p = op.center + wl.dir * f * op.width + wl.normal * sgn * step
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= x < W and 0 <= y < H:
                    votes.append(int(mask[y, x]))
                else:
                    votes.append(BG)
            vals, cnt = np.unique(votes, return_counts=True)
            v = int(vals[cnt.argmax()])
            if v == ROOM:
                label = "room"
                break
            if v == BG:
                label = "outside"
                break
        sides.append(label)
    known = [s for s in sides if s is not None]
    if "outside" in known and len(known) == 2:
        return "external"
    if known == ["room", "room"]:
        return "internal"
    if "outside" in known:
        return "external"
    return "unknown"


def rasterize_walls(shape, walls: list[Wall]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for w in walls:
        fill_convex(m, w.body(0.5 * w.joined[0], 0.5 * w.joined[1]), 1)
    return m > 0


def extract_rooms(mask: np.ndarray, blocked: np.ndarray, min_area: int, eps: float, cell_fill: float | None = None):
    """Помещения = компоненты класса «помещение» вне тел стен и проёмов.

    cell_fill: если задан, свободная ячейка между восстановленными стенами, в
    которой доля пикселей «помещение» не ниже порога, берётся целиком: контур
    доходит до граней стен, а не повторяет шум маски.
    """
    room = (mask == ROOM) & ~blocked
    if cell_fill is not None:
        free = (~blocked).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        frac = np.bincount(lab[room], minlength=n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
        good = frac >= cell_fill
        good[0] = False
        H, W = mask.shape
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        good[border] = False  # ячейка, касающаяся края картинки, — это «снаружи»
        room = room | good[lab]
    region = room.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(region, connectivity=4)
    rooms = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = st[k, :4]
        sub = (lab[y - 0:y + h, x:x + w] == k).astype(np.uint8)
        sub = np.pad(sub, 1)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + np.array([x - 1, y - 1])
        if len(c) < 3:
            continue
        rooms.append({"poly": c.astype(int), "pixels": (lab == k)})
    return rooms


def _poly_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0].astype(float), poly[:, 1].astype(float)
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


# ----------------------------------------------------------------------------- main entry

@dataclass
class Result:
    json: dict
    vec: np.ndarray           # растеризованная геометрия, индексная маска
    walls: list
    rooms: list
    openings: list
    defects_found: dict       # {"gap": [...], "gap_opening": [...], "double": [...]}
    defects_after: dict
    applied: list             # исправления (Defect)
    seconds: float
    solids: list = field(default_factory=list)


def _confidence(probs, cls: int, region: np.ndarray, shape) -> float | None:
    """Средняя вероятность класса внутри области; probs в разрешении сети."""
    if probs is None:
        return None
    p = probs[cls]
    h, w = p.shape
    if (h, w) != shape:
        r = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        r = region
    if not r.any():
        return None
    v = float(p[r].mean())
    return round(v / 255.0 if p.dtype == np.uint8 else v, 3)


def reconstruct(mask: np.ndarray, probs: np.ndarray | None = None, fix: bool = True,
                plan_id: str = "", image_path: str = "", mask_path: str = "",
                gap_gate: float | None = None, double_mode: str = "max",
                fix_gaps_on: bool = True, fix_doubles_on: bool = True,
                room_cell_fill: float | None = None) -> Result:
    """Полный пайплайн геометрии по маске. fix=False — без исправления ошибок стен."""
    t_start = time.perf_counter()
    mask = to_index(mask)
    H, W = mask.shape
    s = 1024.0 / max(H, W)                     # масштаб метрики заказчика
    body = (mask == WALL) | (mask == DOOR) | (mask == WINDOW)
    t0 = estimate_thickness(body) or 4.0
    tol = max(2.0, 0.25 * t0)

    solids: list = []
    walls = extract_walls(body, t0, solids)
    walls = dedupe_walls(walls, body)
    snap_junctions(walls, tol)

    gaps = find_gaps(walls, mask, tol)
    doubles = find_doubles(walls)
    found = {"gap": [d for d, _ in gaps if d.kind == "gap"],
             "gap_opening": [d for d, _ in gaps if d.kind == "gap_opening"],
             "double": doubles}
    applied: list[Defect] = []
    if fix:
        if fix_doubles_on:
            applied += fix_doubles(walls, doubles, mode=double_mode)
        # после слияния индексы сдвинулись — ищем разрывы заново
        snap_junctions(walls, tol)
        gaps = find_gaps(walls, mask, tol)
        if gap_gate is not None and probs is not None:
            gaps = [g for g in gaps if _gap_prob(g[0], probs, (H, W)) >= gap_gate]
        if fix_gaps_on:
            applied += fix_gaps(walls, gaps)
        walls = dedupe_walls(walls, body)
        snap_junctions(walls, tol)
    after_g = find_gaps(walls, mask, tol)
    after = {"gap": [d for d, _ in after_g if d.kind == "gap"],
             "gap_opening": [d for d, _ in after_g if d.kind == "gap_opening"],
             "double": find_doubles(walls)}

    for i, w in enumerate(walls, 1):
        w.id = f"wall_{i}"

    min_open = max(4, int(round(20 / (s * s))))
    openings = extract_openings(mask, walls, min_open, max(tol, 0.5 * t0))
    for op in openings:
        op.opening_kind = classify_opening_sides(op, walls, mask)

    wall_r = rasterize_walls((H, W), walls)
    for so in solids:
        x, y, w_, h_ = so["pixels_box"]
        wall_r[y:y + h_, x:x + w_] |= so["pixels"]
    open_r = np.zeros((H, W), np.uint8)
    for op in openings:
        fill_convex(open_r, op.poly, 1)
    blocked = wall_r | (open_r > 0)
    rooms = extract_rooms(mask, blocked, min_area=max(10, int(round(50 / (s * s)))), eps=1.0,
                          cell_fill=room_cell_fill)

    # растр геометрии: помещение, стена, окно, дверь (порядок как в разметке)
    vec = np.zeros((H, W), np.uint8)
    for r in rooms:
        cv2.fillPoly(vec, [r["poly"].astype(np.int32)], ROOM)
    vec[wall_r] = WALL
    for cls, name in ((WINDOW, "window"), (DOOR, "door")):
        for op in openings:
            if op.kind == name:
                fill_convex(vec, op.poly, cls)

    seconds = time.perf_counter() - t_start
    doc = build_json(plan_id, image_path, mask_path, (W, H), rooms, walls, openings, probs, solids)
    return Result(doc, vec, walls, rooms, openings, found, after, applied, seconds, solids)


def _gap_prob(d: Defect, probs, shape) -> float:
    if d.poly is None:
        return 1.0
    m = np.zeros(shape, np.uint8)
    fill_convex(m, d.poly, 1)
    c = _confidence(probs, WALL, m > 0, shape)
    return 1.0 if c is None else c


def build_json(plan_id, image_path, mask_path, size, rooms, walls, openings, probs, solids=()) -> dict:
    W, H = size
    shape = (H, W)
    j_rooms = []
    for i, r in enumerate(rooms, 1):
        poly = r["poly"]
        item = {"id": f"room_{i}", "type": "room",
                "polygon": [{"x": int(x), "y": int(y)} for x, y in poly],
                "bbox": _bbox(poly), "area_px": round(_poly_area(poly), 1)}
        c = _confidence(probs, ROOM, r["pixels"], shape)
        if c is not None:
            item["confidence"] = c
        j_rooms.append(item)
    j_walls = []
    for w in walls:
        poly = w.body(0.5 * w.joined[0], 0.5 * w.joined[1])
        item = {"id": w.id, "type": "wall", "length_px": round(w.length, 1),
                "bbox": _bbox(poly),
                "axis": {"x1": round(float(w.p0[0]), 1), "y1": round(float(w.p0[1]), 1),
                         "x2": round(float(w.p1[0]), 1), "y2": round(float(w.p1[1]), 1)},
                "thickness_px": round(float(w.t), 1)}
        if probs is not None:
            m = np.zeros(shape, np.uint8)
            fill_convex(m, poly, 1)
            c = _confidence(probs, WALL, m > 0, shape)
            if c is not None:
                item["confidence"] = c
        j_walls.append(item)
    j_doors, j_windows = [], []
    for op in openings:
        lst = j_doors if op.kind == "door" else j_windows
        op.id = f"{op.kind}_{len(lst) + 1}"
        t = walls[op.host].t if op.host is not None else float(min(
            np.hypot(*(op.poly[1] - op.poly[2])), np.hypot(*(op.poly[0] - op.poly[1]))))
        item = {"id": op.id, "type": op.kind,
                "host_wall_id": walls[op.host].id if op.host is not None else None,
                "width_px": round(float(op.width), 1),
                "center": {"x": round(float(op.center[0]), 1), "y": round(float(op.center[1]), 1)},
                "bbox": _bbox(op.poly),
                "area_px": round(float(op.width * t), 1),
                "opening_kind": op.opening_kind}
        if probs is not None:
            x, y, w, h = op.comp_box
            full = np.zeros(shape, bool)
            full[y:y + h, x:x + w] = op.comp
            c = _confidence(probs, DOOR if op.kind == "door" else WINDOW, full, shape)
            if c is not None:
                item["confidence"] = c
        lst.append(item)
    j_solids = []
    for i, so in enumerate(solids, 1):
        poly = so["poly"]
        j_solids.append({"id": f"solid_{i}", "type": "solid",
                         "polygon": [{"x": int(x), "y": int(y)} for x, y in poly],
                         "bbox": _bbox(poly), "area_px": round(_poly_area(poly), 1)})
    return {
        "schema": {"name": "floorplan_vector_plan"},
        "metadata": {"source": plan_id, "source_image_path": image_path, "source_mask_path": mask_path},
        "image_size": {"width": int(W), "height": int(H)},
        "entities": {"rooms": j_rooms, "walls": j_walls, "doors": j_doors, "windows": j_windows, "solids": j_solids},
        "summary": {"rooms": len(j_rooms), "walls": len(j_walls), "doors": len(j_doors), "windows": len(j_windows)},
        "scale": None,
    }
