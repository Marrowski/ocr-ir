from dataclasses import dataclass, field

import cv2
import numpy as np

INK = "ink"
DOWN, RIGHT = "↓", "→"


@dataclass
class Ruling:
    rows: np.ndarray
    columns: np.ndarray
    spans: dict[tuple[int, int], int] = field(default_factory=dict)
    marks: dict[tuple[int, int], str] = field(default_factory=dict)
    words: set[tuple[int, int]] = field(default_factory=set)
    tails: set[tuple[int, int]] = field(default_factory=set)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows) - 1, len(self.columns) - 1


def _tracks(mask: np.ndarray, tolerance: int) -> list[np.ndarray]:
    step, width = 6, mask.shape[1]
    active, finished = [], []
    for x in range(0, width - step, step):
        hit = mask[:, x : x + step].any(axis=1).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], hit, [0]))))
        centres = [(a + b - 1) / 2 for a, b in zip(edges[::2], edges[1::2]) if b - a <= 4 * tolerance]
        used = set()
        for track in active:
            last_x, last_y = track[-1]
            back = track[max(0, len(track) - 25)]
            slope = (last_y - back[1]) / (last_x - back[0]) if last_x - back[0] > 60 else 0.0
            expected = last_y + slope * (x - last_x)
            best = min((i for i in range(len(centres)) if i not in used), key=lambda i: abs(centres[i] - expected), default=None)
            if best is not None and abs(centres[best] - expected) <= tolerance:
                track.append((x, centres[best]))
                used.add(best)
        finished += [t for t in active if x - t[-1][0] > width * 0.08]
        active = [t for t in active if x - t[-1][0] <= width * 0.08]
        active += [[(x, centre)] for i, centre in enumerate(centres) if i not in used]
    return [np.array(t) for t in finished + active]


def _curves(tracks: list[np.ndarray], length: int, gap: float) -> np.ndarray:
    x = np.arange(length)
    curves = sorted((np.interp(x, t[:, 0], t[:, 1]) for t in tracks), key=lambda c: c.mean())
    result = []
    for curve in curves:
        if not result or (curve - result[-1]).mean() > gap:
            result.append(curve)
    return np.array(result)


def find(gray: np.ndarray) -> Ruling | None:
    height, width = gray.shape
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thick = cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)), np.ones((3, 1), np.uint8))
    across = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, max(30, width // 40)), np.uint8))
    tracks = _tracks(across > 0, 5)
    long = [t for t in tracks if t[-1, 0] - t[0, 0] > width * 0.7]
    if len(long) < 2:
        return None
    left, right = np.median([t[0, 0] for t in long]), np.median([t[-1, 0] for t in long])
    edge = width * 0.05
    rows = _curves([t for t in long if t[0, 0] < left + edge and t[-1, 0] > right - edge], width, 12)
    if len(rows) < 6:
        return None

    rows = _add_short_rows([t for t in tracks if t[0, 0] < left + edge and t[-1, 0] - t[0, 0] > width * 0.25], rows)
    rows = _add_faint_rows(ink, rows)
    row_height = np.median(np.diff(rows.mean(axis=1)))
    thick = cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)), np.ones((1, 3), np.uint8))
    down = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((max(20, int(row_height * 0.6)), 1), np.uint8))
    chains = _column_chains(thick, rows)
    count_rows = len(rows) - 1
    middles = (rows[:-1] + rows[1:]) / 2

    def curve(chain: dict[int, float]) -> np.ndarray:
        points = sorted((middles[r][int(x)], x) for r, x in chain.items())
        return np.interp(np.arange(height), [y for y, _ in points], [x for _, x in points])

    if count_rows < 8:
        chains = [chain for chain in chains if len(chain) >= 0.45 * count_rows]
    merged: list[dict[int, float]] = []
    for chain in sorted((chain for chain in chains if len(chain) >= 2), key=len, reverse=True):
        centre = np.median(list(chain))
        home = next((m for m in merged if abs(curve(m)[int(middles[int(centre)].mean())] - np.median(list(chain.values()))) < 12), None)
        if home is None:
            merged.append(dict(chain))
        else:
            home.update({r: x for r, x in chain.items() if r not in home})
    merged = [_without_letters(chain) for chain in merged]
    merged = [chain for chain in merged if len(chain) >= max(2, 0.55 * count_rows)]
    found = sorted(((curve(chain), chain) for chain in merged), key=lambda item: item[0].mean())
    columns = [line for line, _ in found]
    present = [set(chain) for _, chain in found]
    if not columns or columns[0].mean() > left + 25:
        columns.insert(0, np.full(height, left))
        present.insert(0, set(range(count_rows)))
    if columns[-1].mean() < right - 25:
        columns.append(np.full(height, right))
        present.append(set(range(count_rows)))
    if len(columns) < 3 or len(rows) * len(columns) > 5000:
        return None
    ruling = Ruling(rows, np.array(columns))
    joined = {(r, c) for c in range(1, len(columns) - 1) for r in range(count_rows) if r not in present[c]}
    hidden = {
        (r, c) for r, c in joined
        if 0 < r < count_rows - 1 and not {(r - 1, c), (r + 1, c)} & joined and _border(ink, ruling, r, c) >= 0.9
    }
    _inspect(ruling, ink, across, down, joined - hidden)
    return ruling


def _border(ink: np.ndarray, ruling: Ruling, r: int, c: int) -> float:
    line = ruling.columns[c]
    at = int(line[int(np.clip((ruling.rows[r].mean() + ruling.rows[r + 1].mean()) / 2, 0, len(ink) - 1))])
    at = int(np.clip(at, 0, ink.shape[1] - 1))
    ys = np.linspace(ruling.rows[r][at], ruling.rows[r + 1][at], 46)[3:-3].astype(int)
    ys = np.clip(ys, 0, len(ink) - 1)
    xs = line[ys].astype(int)
    return max(
        np.mean([ink[y, max(x + shift - 2, 0) : x + shift + 3].any() for y, x in zip(ys, xs)])
        for shift in range(-6, 7)
    )


def _add_short_rows(tracks: list[np.ndarray], rows: np.ndarray) -> np.ndarray:
    result = list(rows)
    for track in sorted(tracks, key=lambda t: t[0, 0] - t[-1, 0]):
        xs, ys = track[:, 0].astype(int), track[:, 1]
        apart = [np.median(ys - row[xs]) for row in rows]
        near = min(range(len(rows)), key=lambda n: abs(apart[n]))
        line = rows[near] + apart[near]
        if rows[0].mean() < line.mean() < rows[-1].mean() and min(abs(np.median(line - row)) for row in result) > 25:
            result.append(line)
    return np.array(sorted(result, key=lambda row: row.mean()))


def _add_faint_rows(ink: np.ndarray, rows: np.ndarray) -> np.ndarray:
    typical = np.median(np.diff(rows.mean(axis=1)))
    x = np.arange(ink.shape[1])
    result = [rows[0]]
    for upper, lower in zip(rows, rows[1:]):
        parts = round((lower - upper).mean() / typical)
        for k in range(1, parts):
            expected = upper + (lower - upper) * k / parts
            shifts = range(-int(typical * 0.2), int(typical * 0.2) + 1)

            def filled(shift: int) -> float:
                y = np.clip((expected + shift).astype(int), 1, len(ink) - 2)
                return ((ink[y, x] > 0) | (ink[y - 1, x] > 0) | (ink[y + 1, x] > 0)).mean()

            best = max(shifts, key=filled)
            if filled(best) > 0.5:
                result.append(expected + best)
        result.append(lower)
    return np.array(result)


def _without_letters(chain: dict[int, float]) -> dict[int, float]:
    if len(chain) < 8:
        return chain
    slope, start = np.polyfit(list(chain), list(chain.values()), 1)
    middle = np.median([x - slope * r - start for r, x in chain.items()])
    straight = {r: x for r, x in chain.items() if abs(x - slope * r - start - middle) <= 4}
    return {r: x for r, x in straight.items() if r - 1 in straight or r + 1 in straight}


def _column_chains(ink: np.ndarray, rows: np.ndarray) -> list[dict[int, float]]:
    width = ink.shape[1]
    x = np.arange(width, dtype=np.float32)
    open_chains, chains = [], []
    for r in range(len(rows) - 1):
        steps = np.linspace(0.06, 0.94, 40, dtype=np.float32)[:, None]
        ys = rows[r].astype(np.float32) * (1 - steps) + rows[r + 1].astype(np.float32) * steps
        band = cv2.remap(ink, np.repeat(x[None], 40, 0), ys, cv2.INTER_NEAREST)
        filled = (cv2.dilate(band, np.ones((1, 5), np.uint8)) > 0).mean(axis=0) >= 0.9
        edges = np.flatnonzero(np.diff(np.concatenate(([0], filled.astype(np.int8), [0]))))
        centres = [(a + b - 1) / 2 for a, b in zip(edges[::2], edges[1::2]) if b - a <= 34]
        for chain in open_chains:
            last = max(chain)
            near = min(centres, key=lambda c: abs(c - chain[last]), default=None)
            if near is not None and abs(near - chain[last]) <= 7:
                chain[r] = near
                centres.remove(near)
        chains += [chain for chain in open_chains if max(chain) < r - 2]
        open_chains = [chain for chain in open_chains if max(chain) >= r - 2] + [{r: c} for c in centres]
    return chains + open_chains


def _inspect(ruling: Ruling, ink: np.ndarray, across: np.ndarray, down: np.ndarray, joined: set) -> None:
    height, width = ink.shape
    count_rows, count_columns = ruling.shape

    def cover(lines: list[np.ndarray], strokes: np.ndarray, narrow: int, wide: int) -> np.ndarray:
        thin, broad = np.zeros_like(ink), np.zeros_like(ink)
        cv2.polylines(thin, lines, False, 255, narrow)
        cv2.polylines(broad, lines, False, 255, wide)
        return thin | (broad & cv2.dilate(strokes, np.ones((3, 3), np.uint8)))

    level = [np.stack([np.arange(width), curve], 1).astype(np.int32) for curve in ruling.rows]
    upright = [np.stack([curve, np.arange(height)], 1).astype(np.int32) for curve in ruling.columns]
    printed = cover(level, across, 7, 15) | cover(upright, down, 9, 25)
    written = cv2.bitwise_and(ink, cv2.bitwise_not(printed))

    row_height = np.median(np.diff(ruling.rows.mean(axis=1)))
    strokes = cv2.morphologyEx(cv2.dilate(written, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((max(15, int(row_height * 0.4)), 1), np.uint8))
    strokes = cv2.morphologyEx(cv2.dilate(strokes, np.ones((1, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 1), np.uint8))
    vertical = _long_parts(strokes, min_height=row_height * 1.3)
    strokes = cv2.morphologyEx(cv2.dilate(written, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, 35), np.uint8))
    strokes = cv2.morphologyEx(cv2.dilate(strokes, np.ones((5, 1), np.uint8)), cv2.MORPH_CLOSE, np.ones((1, 31), np.uint8))
    horizontal = _long_parts(strokes, min_width=row_height * 1.6)

    for r in range(count_rows):
        c = 0
        while c < count_columns:
            span = 1
            while (r, c + span) in joined:
                span += 1
            if span > 1:
                ruling.spans[r, c] = span
            y = int(np.clip((ruling.rows[r].mean() + ruling.rows[r + 1].mean()) / 2, 0, height - 1))
            x1, x2 = int(ruling.columns[c][y]) + 6, int(ruling.columns[c + span][y]) - 6
            middle = int(np.clip((x1 + x2) / 2, 0, width - 1))
            y1, y2 = int(ruling.rows[r][middle]) + 5, int(ruling.rows[r + 1][middle]) - 5
            if x2 - x1 > 6 and y2 - y1 > 6:
                full = written[y1:y2, x1:x2]
                cell = full.copy()
                if c and written[y1:y2, max(x1 - 32, 0) : x1 - 14].any():
                    count, labels, stats, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
                    for i in range(1, count):
                        start, size = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_WIDTH]
                        if start <= 5 and start + size < (x2 - x1) * 0.45:
                            cell[labels == i] = 0
                lines = vertical[y1:y2, x1:x2], horizontal[y1:y2, x1:x2]
                mark = _classify(cell, *lines)
                if mark in (INK, DOWN):
                    mark = _classify(full, *lines)
                if mark:
                    ruling.marks[r, c] = mark
                used = np.flatnonzero((cv2.medianBlur(cell, 3) > 0).sum(axis=0) >= 2)
                if mark == INK and len(used) and np.ptp(used) > row_height * 1.3:
                    ruling.words.add((r, c))
                if mark == INK and span == 1 and len(used) and used.max() < (x2 - x1) * 0.8 and (r, c - 1) in ruling.words and written[y1:y2, x1 : x1 + 4].any() and written[y1:y2, max(x1 - 24, 0) : x1 - 12].any():
                    ruling.tails.add((r, c))
            c += span

    for (r, c), mark in sorted(ruling.marks.items()):
        if mark != INK or ruling.marks.get((r, c - 1)) != RIGHT:
            continue
        y = int((ruling.rows[r].mean() + ruling.rows[r + 1].mean()) / 2)
        x1, x2 = int(ruling.columns[c][y]) + 6, int(ruling.columns[c + ruling.spans.get((r, c), 1)][y]) - 6
        middle = int(np.clip((x1 + x2) / 2, 0, width - 1))
        ys, xs = np.nonzero(cv2.medianBlur(written[int(ruling.rows[r][middle]) + 5 : int(ruling.rows[r + 1][middle]) - 5, x1:x2], 3))
        if len(xs) and np.ptp(xs) > (x2 - x1) * 0.4 and np.ptp(np.percentile(ys, [2, 98])) < row_height * 0.25:
            ruling.marks[r, c] = RIGHT
            ruling.words.discard((r, c))

    for (r, c), mark in sorted(ruling.marks.items(), reverse=True):
        if mark != INK or ruling.marks.get((r + 1, c)) != DOWN:
            continue
        top, bottom = int(ruling.rows[r].mean()) + 5, int(ruling.rows[r + 1].mean()) - 5
        x1, x2 = int(ruling.columns[c][top]) + 8, int(ruling.columns[c + ruling.spans.get((r, c), 1)][top]) - 8
        cell = cv2.medianBlur(written[top:bottom, x1:x2], 3)
        ys, xs = np.nonzero(cell[int(row_height * 0.4) :])
        if len(xs) and np.ptp(xs) < row_height * 0.35 and ys.max() + int(row_height * 0.4) > (bottom - top) * 0.6:
            ruling.marks[r, c] = DOWN


def _long_parts(mask: np.ndarray, min_height: float = 0, min_width: float = 0) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_HEIGHT] >= min_height and stats[i, cv2.CC_STAT_WIDTH] >= min_width]
    return np.isin(labels, keep)


def _classify(written: np.ndarray, vertical: np.ndarray, horizontal: np.ndarray) -> str | None:
    height, width = written.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats(written, connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 12]
    inner = np.isin(labels, big)
    core = inner[int(min(height * 0.18, 14)) : max(int(max(height * 0.85, height - 14)), 1), int(min(width * 0.08, 12)) : max(width - int(min(width * 0.08, 12)), 1)]
    if core.sum() < max(18, 0.0025 * height * width):
        return None

    def apart(line: np.ndarray) -> float:
        return (inner & ~cv2.dilate(line.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).sum() / inner.sum()

    sides = np.flatnonzero(vertical.any(axis=0))
    one_line = len(sides) > 0 and np.ptp(sides) < height * 0.5
    if one_line and vertical.any(axis=1).mean() > 0.3 and apart(vertical) < 0.2:
        return DOWN
    if horizontal.any(axis=0).mean() > 0.55 and apart(horizontal) < 0.2:
        return RIGHT
    return INK


@dataclass
class Strip:
    rows: list[int]
    image: np.ndarray


MAX_STRIP_PIXELS = 1_000_000
MAX_STRIP_WIDTH = 1900
LEFT, TOP, GAP, BLEED = 80, 40, 12, 7


def strips(picture: np.ndarray, ruling: Ruling) -> list[Strip]:
    height, width = picture.shape[:2]
    columns = range(ruling.shape[1])
    x1 = int(max(ruling.columns[0].min() - 6, 0))
    x2 = int(min(ruling.columns[-1].max() + 14, width))
    scale = min(1.0, (MAX_STRIP_WIDTH - LEFT) / (x2 - x1))
    out_width = int((x2 - x1) * scale)
    xs = np.linspace(x1, x2 - 1, out_width, dtype=np.float32)
    bands = {}
    for r in range(ruling.shape[0]):
        if not any((r, c) in ruling.marks for c in columns):
            continue
        upper = np.interp(xs, np.arange(width), ruling.rows[r]) - BLEED
        lower = np.interp(xs, np.arange(width), ruling.rows[r + 1]) + BLEED
        band_height = max(8, int((lower - upper).mean() * scale))
        steps = np.linspace(0, 1, band_height, dtype=np.float32)[:, None]
        ys = (upper[None] * (1 - steps) + lower[None] * steps).astype(np.float32)
        bands[r] = cv2.remap(picture, np.repeat(xs[None], band_height, 0), ys, cv2.INTER_AREA, borderValue=(255, 255, 255))

    parts: list[list[int]] = []
    used = 0
    usual = np.median([len(band) for band in bands.values()]) if bands else 0
    for r, band in bands.items():
        if not parts or (used + len(band) + GAP) * (LEFT + out_width) > MAX_STRIP_PIXELS:
            names = parts and len(parts[-1]) > 1 and len(bands[parts[-1][-1]]) > 2 * usual
            parts.append([parts[-1].pop()] if names else [])
            used = TOP + sum(len(bands[one]) + GAP for one in parts[-1])
        parts[-1].append(r)
        used += len(band) + GAP

    result = []
    for rows in parts:
        image = np.full((TOP + sum(len(bands[r]) + GAP for r in rows), LEFT + out_width, 3), 255, np.uint8)
        y = TOP
        for r in rows:
            image[y : y + len(bands[r]), LEFT:] = bands[r]
            _label(image, f"R{r + 1}", 4, y + len(bands[r]) // 2 + 8)
            y += len(bands[r]) + GAP
        at = int(np.clip(ruling.rows[rows[0]].mean(), 0, height - 1))
        for c in columns:
            middle = (ruling.columns[c][at] + ruling.columns[c + 1][at]) / 2
            _label(image, f"C{c + 1}", int(LEFT + (middle - x1) * scale) - 16, 28)
        result.append(Strip(rows, image))
    return result


def _label(image: np.ndarray, text: str, x: int, y: int) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 220), 2, cv2.LINE_AA)


def sources(ruling: Ruling, least: int = 3) -> dict[tuple[int, int], int]:
    result = {}
    for (r, c), mark in ruling.marks.items():
        if mark != INK:
            continue
        length = 0
        while ruling.marks.get((r + length + 1, c)) == DOWN:
            length += 1
        if length >= least:
            result[r, c] = length
    return result


def close_ups(picture: np.ndarray, ruling: Ruling, cells: list[tuple[int, int]]) -> np.ndarray:
    size, columns = (420, 170), 3
    image = np.full((-(-len(cells) // columns) * size[1], columns * size[0], 3), 255, np.uint8)
    for n, (r, c) in enumerate(cells):
        y = int(np.clip((ruling.rows[r].mean() + ruling.rows[r + 1].mean()) / 2, 0, len(picture) - 1))
        x1, x2 = int(ruling.columns[c][y]) - 6, int(ruling.columns[c + ruling.spans.get((r, c), 1)][y]) + 24
        middle = int(np.clip((x1 + x2) / 2, 0, picture.shape[1] - 1))
        part = picture[max(int(ruling.rows[r][middle]) - 4, 0) : int(ruling.rows[r + 1][middle]) + 4, max(x1, 0) : x2]
        scale = min((size[0] - 90) / part.shape[1], (size[1] - 30) / part.shape[0], 2.5)
        part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        top, side = n // columns * size[1] + 15, n % columns * size[0] + 70
        image[top : top + part.shape[0], side : side + part.shape[1]] = part
        _label(image, str(n + 1), side - 55, top + size[1] // 2 - 15)
    return image
