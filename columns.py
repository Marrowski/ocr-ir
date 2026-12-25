from typing import NamedTuple

import cv2
import numpy as np

LEAST_LINES = 20
MIDDLE = (0.25, 0.75)
GUTTER = 0.012
TALLEST_LINE = 0.02
PIECE_LINES = 20
LONG_LINE = 0.12
MOST_RULED = 0.15
SPECK = 0.001
MARGIN = 0.012

Box = tuple[float, float, float, float]


class Piece(NamedTuple):
    box: Box
    column: bool


def _runs(filled: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], filled.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _ink(gray: np.ndarray) -> np.ndarray:
    ink = (gray < 140).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    speck = max(2, round(gray.shape[1] * SPECK))
    keep = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) > speck
    keep[0] = False
    return keep[labels]


def _lines(ink: np.ndarray) -> list[tuple[int, int]]:
    return [(a, b) for a, b in _runs(ink.sum(axis=1) > 1) if b - a > 3]


def _printed(lines: list[tuple[int, int]]) -> list[int]:
    if len(lines) < 4:
        return [1] * len(lines)
    height, pitch = np.median([b - a for a, b in lines]), np.median(np.diff([a for a, _ in lines]))
    return [max(1, round((b - a - height) / pitch) + 1) for a, b in lines]


def printed(gray: np.ndarray) -> int:
    return sum(_printed(_lines(_ink(gray))))


def halves(gray: np.ndarray) -> int | None:
    lines = _lines(_ink(gray))
    if len(lines) < 4:
        return None
    middle = len(lines) // 2
    return (lines[middle - 1][1] + lines[middle][0]) // 2


def _gutter(ink: np.ndarray) -> tuple[int, int, int] | None:
    height, width = ink.shape
    step = max(4, round(width * GUTTER))
    best = None
    for x in range(int(width * MIDDLE[0]), int(width * MIDDLE[1]) - step, max(1, step // 4)):
        for top, bottom in _runs(~ink[:, x : x + step].any(axis=1)):
            if best is None or bottom - top > best[2] - best[1]:
                best = x, top, bottom
    if best is None:
        return None
    x, top, bottom = best
    right = x + step
    while right < width and not ink[top:bottom, right].any():
        right += 1
    while x > 0 and not ink[top:bottom, x - 1].any():
        x -= 1
    return (x + right) // 2, top, bottom


def _is_list(ink: np.ndarray, lines: list[tuple[int, int]], page_height: int) -> bool:
    if len(lines) < LEAST_LINES or np.median([b - a for a, b in lines]) > page_height * TALLEST_LINE:
        return False
    starts = np.array([np.flatnonzero(ink[a:b].any(axis=0))[0] for a, b in lines])
    return np.mean(np.abs(starts - np.median(starts)) <= ink.shape[1] * 0.04) >= 0.7


def _pieces(lines: list[tuple[int, int]]) -> list[tuple[int, int]]:
    count = -(-len(lines) // PIECE_LINES)
    size, cuts = len(lines) / count, [0]
    for n in range(1, count):
        near = range(max(cuts[-1] + 1, round(size * n - size / 5)), min(len(lines) - 1, round(size * n + size / 5)) + 1)
        cuts.append(max(near, key=lambda i: (lines[i][0] - lines[i - 1][1], -abs(i - size * n))))
    cuts.append(len(lines))
    return [(a, b) for a, b in zip(cuts, cuts[1:])]


def find(gray: np.ndarray) -> list[Piece]:
    ink = _ink(gray)
    height, width = ink.shape
    gutter = _gutter(ink)
    if gutter is None:
        return []
    middle, top, bottom = gutter
    sides = [(0, middle), (middle, width)]
    found = [[(y1, y2) for y1, y2 in _lines(ink[top:bottom, a:b]) if y1 > 0 and y2 < bottom - top] for a, b in sides]
    if not all(found):
        return []
    region = ink[top:bottom].astype(np.uint8)
    long = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, round(width * LONG_LINE)), np.uint8))
    if len(_runs(long.any(axis=1))) > MOST_RULED * max(map(len, found)):
        return []
    if not all(_is_list(ink[top:bottom, a:b], lines, height) for (a, b), lines in zip(sides, found)):
        return []

    def box(x1: int, y1: float, x2: int, y2: float) -> Box:
        part, margin = ink[round(y1) : round(y2), x1:x2], width * MARGIN
        across, down = np.flatnonzero(part.any(axis=0)), np.flatnonzero(part.any(axis=1))
        x1, x2 = max(x1, x1 + across[0] - margin), min(x2, x1 + across[-1] + 1 + margin)
        y1, y2 = max(y1, y1 + down[0] - margin), min(y2, y1 + down[-1] + 1 + margin)
        return 1000 * x1 / width, 1000 * y1 / height, 1000 * x2 / width, 1000 * y2 / height

    first, last = min(lines[0][0] for lines in found) + top, max(lines[-1][1] for lines in found) + top
    above = [b for _, b in _lines(ink[:first])]
    below = [a + last for a, _ in _lines(ink[last:])]
    start = (above[-1] + first) / 2 if above else first
    end = (below[0] + last) / 2 if below else last
    result = [Piece(box(0, 0, width, start), False)] if above else []
    for (left, right), lines in zip(sides, found):
        for a, b in _pieces(lines):
            y1 = (lines[a - 1][1] + lines[a][0]) / 2 + top if a else start
            y2 = (lines[b - 1][1] + lines[b][0]) / 2 + top if b < len(lines) else end
            result.append(Piece(box(left, y1, right, y2), True))
    return result + ([Piece(box(0, end, width, height), False)] if below else [])
