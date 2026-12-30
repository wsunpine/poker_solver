"""Monte Carlo preflop equity tables over the 169 hand classes.

``heads_up[i, j]`` is the all-in equity of class i against class j.
``multiway[i, r, j]`` factors the three-way equity:
``eq(i | j, k) ~= sum_r multiway[i, r, j] * multiway[i, r, k]``.
``combos[i, j]`` is P(opponent holds j | hero holds i), i.e. card removal.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from games.preflop_holdem import CLASS_INDEX, NUM_CLASSES, RANKS

MULTIWAY_RANK = 32
_BATCH = 200
_CHUNKS = 8  # fixed, so results do not depend on the machine


@dataclass(frozen=True)
class EquityTables:
    heads_up: np.ndarray
    multiway: np.ndarray
    combos: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, heads_up=self.heads_up, multiway=self.multiway, combos=self.combos
        )

    @staticmethod
    def load(path: Path) -> EquityTables:
        with np.load(path) as data:
            return EquityTables(data["heads_up"], data["multiway"], data["combos"])


def _class_of(a: int, b: int) -> int:
    hi, lo = max(a // 4, b // 4), min(a // 4, b // 4)
    if hi == lo:
        return CLASS_INDEX[RANKS[hi] * 2]
    return CLASS_INDEX[RANKS[hi] + RANKS[lo] + ("s" if a % 4 == b % 4 else "o")]


@lru_cache(maxsize=1)
def all_combos() -> tuple[np.ndarray, np.ndarray]:
    """All 1326 combos sorted by class, plus the class of each. Card = 4*rank+suit."""
    pairs = sorted(combinations(range(52), 2), key=lambda c: _class_of(*c))
    return np.array(pairs), np.array([_class_of(*c) for c in pairs])


@lru_cache(maxsize=1)
def class_combo_counts() -> np.ndarray:
    return np.bincount(all_combos()[1], minlength=NUM_CLASSES)


def removal_matrix() -> np.ndarray:
    hands, classes = all_combos()
    disjoint = (hands[:, None, :, None] != hands[None, :, None, :]).all(axis=(2, 3))
    starts = np.searchsorted(classes, np.arange(NUM_CLASSES))
    counts = np.add.reduceat(disjoint[starts].astype(np.float64), starts, axis=1)
    return counts / 1225.0


@lru_cache(maxsize=1)
def _mask_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = 1 << 13
    top = np.zeros((6, size), dtype=np.int64)
    straight = np.full(size, -1, dtype=np.int64)
    for mask in range(size):
        bits = [r for r in range(12, -1, -1) if mask >> r & 1]
        for n in range(1, 6):
            value = 0
            for bit in bits[:n]:
                value |= 1 << bit
            top[n, mask] = value
        for hi in range(12, 3, -1):
            if mask >> (hi - 4) & 31 == 31:
                straight[mask] = hi
                break
        else:
            if mask & 0b1000000001111 == 0b1000000001111:
                straight[mask] = 3
    return top[1], top[2], top[5], straight


def evaluate(cards: np.ndarray) -> np.ndarray:
    """Score seven-card hands of shape (..., 7); a larger score wins."""
    top1, top2, top5, straight = _mask_tables()
    ranks, suits = cards // 4, cards % 4
    # Three bits per rank/suit hold counts of up to four / seven cards.
    rank_counts = (np.int64(1) << (3 * ranks)).sum(axis=-1)
    suit_counts = (np.int64(1) << (3 * suits)).sum(axis=-1)
    masks = [np.zeros(rank_counts.shape, dtype=np.int64) for _ in range(5)]
    for r in range(13):
        count = rank_counts >> (3 * r) & 7
        for k in range(1, 5):
            masks[k] |= (count >= k).astype(np.int64) << r
    any_, ge2, ge3, ge4 = masks[1:]

    flush = np.zeros(rank_counts.shape, dtype=np.int64)
    bits = np.int64(1) << ranks
    for s in range(4):
        has = (suit_counts >> (3 * s) & 7) >= 5
        if has.any():
            flush[has] = np.bitwise_or.reduce(np.where(suits[has] == s, bits[has], 0), axis=-1)

    trip = top1[ge3]
    full_pair = top1[ge2 & ~trip]
    pair = top1[ge2]
    two_pair = top2[ge2]
    quad = top1[ge4]

    def score(category: int, major: np.ndarray, minor: np.ndarray | int = 0) -> np.ndarray:
        return (category << 26) + (major << 13) + minor

    kicker3 = top1[any_ & ~pair]
    kicker3 = kicker3 | top2[any_ & ~pair & ~kicker3]
    is_two = two_pair != pair
    paired = np.where(
        is_two, score(2, two_pair, top1[any_ & ~two_pair]), score(1, pair, kicker3)
    )
    rules: list[tuple[np.ndarray, np.ndarray]] = [
        ((flush > 0) & (straight[flush] >= 0), score(8, straight[flush])),
        (ge4 > 0, score(7, quad, top1[any_ & ~quad])),
        ((trip > 0) & (full_pair > 0), score(6, trip, full_pair)),
        (flush > 0, score(5, top5[flush])),
        (straight[any_] >= 0, score(4, straight[any_])),
        (trip > 0, score(3, trip, top2[any_ & ~trip])),
        (ge2 > 0, paired),
    ]
    return np.select([c for c, _ in rules], [v for _, v in rules], default=score(0, top5[any_]))


def _simulate(boards: int, seed: np.random.SeedSequence) -> tuple[np.ndarray, ...]:
    """Accumulate win counts, matchup counts, valid boards and three-way moments.

    One representative combo per hero class is enough because boards are suit-symmetric.
    """
    rng = np.random.default_rng(seed)
    hands, classes = all_combos()
    starts = np.searchsorted(classes, np.arange(NUM_CLASSES))
    heroes = hands[starts]
    disjoint = (heroes[:, None, :, None] != hands[None, :, None, :]).all(axis=(2, 3))

    valid_boards = np.zeros(NUM_CLASSES)
    wins = np.zeros((NUM_CLASSES, NUM_CLASSES))
    seen = np.zeros((NUM_CLASSES, NUM_CLASSES))
    gram = np.zeros((NUM_CLASSES, NUM_CLASSES, NUM_CLASSES), dtype=np.float32)
    done = 0
    while done < boards:
        size = min(_BATCH, boards - done)
        done += size
        board = np.argpartition(rng.random((size, 52)), 5, axis=1)[:, :5]
        clash = (hands[None, :, :, None] == board[:, None, None, :]).any(axis=(2, 3))
        cards = np.empty((size, len(hands), 7), dtype=np.int64)
        cards[:, :, :2] = hands
        cards[:, :, 2:] = board[:, None, :]
        scores = evaluate(cards)
        hero_scores = scores[:, starts]
        alive = ~clash[:, starts]
        batch_wins = np.empty((size, NUM_CLASSES, NUM_CLASSES), dtype=np.float32)
        for b in range(size):
            usable = disjoint & ~clash[b] & alive[b][:, None]
            hero, villain = hero_scores[b][:, None], scores[b]
            result = ((hero > villain) + 0.5 * (hero == villain)).astype(np.float32) * usable
            batch_wins[b] = np.add.reduceat(result, starts, axis=1)
            seen += np.add.reduceat(usable.astype(np.float32), starts, axis=1)
        wins += batch_wins.sum(axis=0)
        valid_boards += alive.sum(axis=0)
        by_hero = batch_wins.transpose(1, 0, 2)
        gram += by_hero.transpose(0, 2, 1) @ by_hero
    return wins, seen, valid_boards, gram


def build_equity_tables(boards: int = 40000, seed: int = 7) -> EquityTables:
    """Estimate equities from about ``boards`` random boards, using all cores."""
    seeds = np.random.SeedSequence(seed).spawn(_CHUNKS)
    sizes = [max(1, boards // _CHUNKS)] * _CHUNKS
    workers = min(_CHUNKS, os.cpu_count() or 1)
    # Workers inherit this, so BLAS threads do not multiply with processes.
    previous = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            parts = pool.map(_simulate, sizes, seeds)
            wins, seen, valid_boards, gram = next(parts)
            for part in parts:
                for total, extra in zip((wins, seen, valid_boards, gram), part):
                    total += extra
    finally:
        if previous is None:
            del os.environ["OPENBLAS_NUM_THREADS"]
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = previous

    raw = wins / np.maximum(seen, 1)
    heads_up = 0.5 * (raw + 1.0 - raw.T)
    expected = np.maximum(seen / valid_boards[:, None], 1e-9)
    gram /= valid_boards[:, None, None]
    gram /= expected[:, :, None]
    gram /= expected[:, None, :]
    values, vectors = np.linalg.eigh(gram.astype(np.float64))
    values = np.maximum(values[:, -MULTIWAY_RANK:], 0)
    factors = vectors[:, :, -MULTIWAY_RANK:] * np.sqrt(values)[:, None, :]
    return EquityTables(
        heads_up.astype(np.float32),
        factors.transpose(0, 2, 1).astype(np.float32),
        removal_matrix().astype(np.float32),
    )


def load_or_build(path: Path, boards: int = 40000, seed: int = 7) -> EquityTables:
    if path.exists():
        return EquityTables.load(path)
    tables = build_equity_tables(boards, seed)
    tables.save(path)
    return tables
