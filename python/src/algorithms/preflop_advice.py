"""Query a solved preflop game: action advice, range charts and leak review."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from games.preflop_holdem import (
    ACTION_CODES,
    BB,
    CALL,
    FOLD,
    HAND_CLASSES,
    NUM_CLASSES,
    POSITIONS,
    POSTFLOP_ORDER,
    RAISE,
    SB,
    Node,
    PreflopConfig,
    build_tree,
    parse_hand,
)

from algorithms.preflop_cfr import PreflopSolver
from algorithms.preflop_equity import EquityTables, class_combo_counts

IN_RANGE = 0.02  # below this own reach, average frequencies are noise
RARE_LINE = 1e-5
MISTAKE_BB = 0.05
MIXED_FREQ = 0.15


class LineError(ValueError):
    """An action line that the tree does not contain."""

    def __init__(self, key: str, **details: str) -> None:
        super().__init__(f"{key}: {details}")
        self.key = key
        self.details = details


@dataclass
class Solution:
    cfg: PreflopConfig
    nodes: list[Node]
    row_of: np.ndarray
    strategy: np.ndarray
    evs: np.ndarray
    arrival: np.ndarray
    tables: EquityTables
    meta: dict

    @staticmethod
    def from_solver(solver: PreflopSolver) -> Solution:
        strategy = solver.average_strategy()
        evs, arrival = solver.action_evs(strategy)
        meta = {
            "config": solver.cfg.to_dict(),
            "model": asdict(solver.model),
            "iterations": solver.iterations,
            "best_response_gains_bb": solver.best_response_gains(strategy).tolist(),
        }
        return Solution(
            solver.cfg, solver.nodes, solver.row_of, strategy, evs, arrival, solver.tables, meta
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, strategy=self.strategy, evs=self.evs, arrival=self.arrival,
            meta=np.array(json.dumps(self.meta)),
        )

    @staticmethod
    def load(path: Path, tables: EquityTables) -> Solution:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            arrays = data["strategy"], data["evs"], data["arrival"]
        cfg = PreflopConfig(**meta["config"])
        nodes = build_tree(cfg)
        row_of = np.full(len(nodes), -1)
        decisions = [i for i, n in enumerate(nodes) if not n.is_terminal]
        row_of[decisions] = np.arange(len(decisions))
        return Solution(cfg, nodes, row_of, *arrays, tables, meta)

    def own_reach(self, index: int, player: int) -> np.ndarray:
        """Average-strategy reach of ``player`` along the line to a node."""
        reach = np.ones(NUM_CLASSES)
        current = 0
        for actor, action in self.nodes[index].history:
            if actor == player:
                reach = reach * self.strategy[self.row_of[current], action]
            current = self.nodes[current].children[action]
        return reach

    def range_frequencies(self, index: int) -> np.ndarray:
        """Action frequencies over the range that actually reaches the node."""
        weights = self.own_reach(index, self.nodes[index].actor) * class_combo_counts()
        if weights.sum() <= 0:
            weights = class_combo_counts().astype(float)
        return self.strategy[self.row_of[index]] @ (weights / weights.sum())


@dataclass
class Spot:
    index: int
    line: list[tuple[int, int]]
    size_notes: list[tuple[str, float, float]] = field(default_factory=list)


def locate(solution: Solution, hero: str, actions: str) -> Spot:
    """Find hero's decision. ``actions`` is like ``"CO:r2.5 BTN:c"``.

    Players who are not mentioned are assumed to have folded in turn.
    """
    hero_id = _position(hero)
    index, line, notes = _follow(solution, actions, hero_id)
    return Spot(_fold_until(solution.nodes, index, hero_id, hero_id), line, notes)


def _fold_until(nodes: list[Node], index: int, target: int, hero_id: int | None) -> int:
    while nodes[index].actor != target:
        if nodes[index].is_terminal or nodes[index].actor == hero_id:
            raise LineError("order", pos=POSITIONS[target])
        index = nodes[index].children[FOLD]
    return index


def _follow(
    solution: Solution, actions: str, hero_id: int | None
) -> tuple[int, list[tuple[int, int]], list[tuple[str, float, float]]]:
    """Walk the listed actions and return the node reached, the line and size notes."""
    nodes = solution.nodes
    index = 0
    line: list[tuple[int, int]] = []
    notes: list[tuple[str, float, float]] = []

    for token in actions.replace(",", " ").split():
        name, _, code = token.partition(":")
        player = _position(name)
        if not code or code[0].lower() not in ACTION_CODES:
            raise LineError("syntax", token=token)
        action = ACTION_CODES.index(code[0].lower())
        index = _fold_until(nodes, index, player, hero_id)
        node = nodes[index]
        if action not in node.children:
            raise _unavailable(node, action)
        index = node.children[action]
        if action != FOLD:
            line.append((player, action))
        if action == RAISE and code[1:]:
            try:
                actual = float(code[1:])
            except ValueError:
                raise LineError("syntax", token=token) from None
            modeled = nodes[index].invested[player]
            if abs(actual - modeled) > 0.25 * modeled:
                notes.append((POSITIONS[player], actual, modeled))
    return index, line, notes


def flop_ranges(solution: Solution, actions: str) -> list[tuple[str, np.ndarray]]:
    """Class weights of the two players who see the flop, out of position first."""
    index, _, _ = _follow(solution, actions, None)
    while not solution.nodes[index].is_terminal:
        index = solution.nodes[index].children[FOLD]
    live = solution.nodes[index].live
    if len(live) != 2:
        raise LineError("not_heads_up", actions=actions)
    order = sorted(live, key=lambda p: POSTFLOP_ORDER[p])
    return [(POSITIONS[p], solution.own_reach(index, p)) for p in order]


def _position(name: str) -> int:
    upper = name.strip().upper()
    if upper not in POSITIONS:
        raise LineError("syntax", token=name)
    return POSITIONS.index(upper)


def _unavailable(node: Node, action: int) -> LineError:
    if node.raises == 0 and action == CALL:
        return LineError("limp")
    legal = "/".join(ACTION_CODES[a] for a in sorted(node.children))
    return LineError("action", action=ACTION_CODES[action], pos=POSITIONS[node.actor], legal=legal)


def spot_kind(solution: Solution, index: int) -> str:
    node = solution.nodes[index]
    if node.raises == 0:
        return "rfi"
    if max(node.invested) >= solution.cfg.stack:
        return "vs_jam"
    if node.raises == 2:
        return "vs_3bet"
    if node.raises >= 3:
        return "vs_4bet"
    if any(action == CALL for _, action in node.history):
        return "vs_squeeze"
    return {SB: "vs_open_sb", BB: "vs_open_bb"}.get(node.actor, "vs_open_ip")


@dataclass
class Advice:
    spot: Spot
    hand: int
    kind: str
    best: int
    frequencies: np.ndarray
    evs: np.ndarray
    legal: list[int]
    in_range: bool
    rare: bool
    players_behind: int
    raise_frequency: float
    raise_is_all_in: bool
    # Only meaningful when facing a raise.
    pot_odds: float = 0.0
    equity: float = 0.0
    villain: int = -1

    def loss(self, action: int) -> float:
        return float(max(self.evs[a] for a in self.legal) - self.evs[action])

    def is_mistake(self, action: int) -> bool:
        mixed = self.in_range and self.frequencies[action] >= MIXED_FREQ
        return not mixed and self.loss(action) >= MISTAKE_BB


def advise(solution: Solution, hero: str, hand: str, actions: str = "") -> Advice:
    spot = locate(solution, hero, actions)
    node = solution.nodes[spot.index]
    row = solution.row_of[spot.index]
    hand_id = parse_hand(hand)
    legal = sorted(node.children)
    frequencies = solution.strategy[row, :, hand_id]
    evs = solution.evs[row, :, hand_id]
    in_range = bool(solution.own_reach(spot.index, node.actor)[hand_id] >= IN_RANGE)
    scores = frequencies if in_range else evs
    best = max(legal, key=lambda a: scores[a])
    current = max(node.invested)
    raise_to = 0.0
    if RAISE in node.children:
        raise_to = max(solution.nodes[node.children[RAISE]].invested)
    acted = {p for p, _ in node.history}
    result = Advice(
        spot=spot,
        hand=hand_id,
        kind=spot_kind(solution, spot.index),
        best=best,
        frequencies=frequencies,
        evs=evs,
        legal=legal,
        in_range=in_range,
        rare=bool(solution.arrival[row, hand_id] < RARE_LINE),
        players_behind=sum(1 for p in node.live if p != node.actor and p not in acted),
        raise_frequency=float(solution.range_frequencies(spot.index)[RAISE]),
        raise_is_all_in=raise_to >= solution.cfg.stack,
    )
    if node.raises > 0:
        to_call = current - node.invested[node.actor]
        result.pot_odds = to_call / (node.pot + to_call)
        weights = solution.own_reach(spot.index, node.aggressor) * solution.tables.combos[hand_id]
        result.equity = float(solution.tables.heads_up[hand_id] @ weights / weights.sum())
        result.villain = node.aggressor
    return result


@dataclass
class Leak:
    kind: str
    best: int
    did: int
    losses: list[float] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)


@dataclass
class Review:
    decisions: int = 0
    mistakes: list[Leak] = field(default_factory=list)
    limps: list[str] = field(default_factory=list)
    skipped: list[tuple[int, Exception]] = field(default_factory=list)

    @property
    def total_loss(self) -> float:
        return sum(sum(leak.losses) for leak in self.mistakes)


def review(solution: Solution, rows: Iterable[dict[str, str]]) -> Review:
    """Group EV losses by leak. Rows need hero, hand, actions and hero_action."""
    result = Review()
    leaks: dict[tuple[str, int, int], Leak] = {}
    for number, row in enumerate(rows, start=1):
        try:
            hero, hand = row["hero"].strip().upper(), row["hand"].strip()
            code = row["hero_action"].strip().lower()[:1]
            if not code or code not in ACTION_CODES:
                raise LineError("syntax", token=row["hero_action"])
            did = ACTION_CODES.index(code)
            advice = advise(solution, hero, hand, row["actions"] or "")
            if did not in advice.legal:
                raise _unavailable(solution.nodes[advice.spot.index], did)
        except LineError as error:
            # Only hero's own limp is hero's leak; an opponent limp is just unsupported.
            if error.key == "limp" and code == "c" and not (row["actions"] or "").strip():
                result.decisions += 1
                result.limps.append(f"{hero} {hand}")
            else:
                result.skipped.append((number, error))
            continue
        except (KeyError, AttributeError, ValueError) as error:
            result.skipped.append((number, error))
            continue
        result.decisions += 1
        if advice.is_mistake(did):
            # EV, not frequency, defines the cost, so it also names the right action.
            best = max(advice.legal, key=lambda a: advice.evs[a])
            key = (advice.kind, best, did)
            leak = leaks.setdefault(key, Leak(*key))
            leak.losses.append(advice.loss(did))
            leak.examples.append(f"{hero} {hand}")
    result.mistakes = sorted(leaks.values(), key=lambda leak: -sum(leak.losses))
    return result


def chart(solution: Solution, spot: Spot) -> list[str]:
    """Return a 13x13 text grid, suited hands above the diagonal."""
    ranks = "AKQJT98765432"
    strategy = solution.strategy[solution.row_of[spot.index]]
    reach = solution.own_reach(spot.index, solution.nodes[spot.index].actor)
    cells = []
    for r, a in enumerate(ranks):
        line = [a]
        for c, b in enumerate(ranks):
            name = a + b + "s" if c > r else b + a + "o" if c < r else a + a
            hand = HAND_CLASSES.index(name)
            if reach[hand] < IN_RANGE:
                line.append("-")
                continue
            action = int(np.argmax(strategy[:, hand]))
            symbol = ".CR"[action]
            line.append(symbol if strategy[action, hand] >= 0.75 else symbol.lower())
        cells.append(" ".join(line))
    return ["  " + " ".join(ranks), *cells]
