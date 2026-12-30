"""Six-max no-limit hold'em preflop game: hand classes, config and betting tree.

All amounts are in big blinds. The tree is an abstraction: open-raise or fold when
unopened, one size per raise level, a five-bet is all-in, no cold calls of
three-bets, and at most ``max_flop_players`` players see a flop.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

RANKS = "23456789TJQKA"
SUITS = "cdhs"
POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB")
NUM_PLAYERS = 6
SB, BB = 4, 5
# Larger number acts later after the flop.
POSTFLOP_ORDER = (2, 3, 4, 5, 0, 1)

FOLD, CALL, RAISE = 0, 1, 2
NUM_ACTIONS = 3
ACTION_CODES = "fcr"


def _build_classes() -> list[str]:
    classes = []
    for hi in range(12, -1, -1):
        for lo in range(12, -1, -1):
            if hi == lo:
                classes.append(RANKS[hi] * 2)
            elif hi > lo:
                classes.append(RANKS[hi] + RANKS[lo] + "s")
                classes.append(RANKS[hi] + RANKS[lo] + "o")
    return classes


HAND_CLASSES: list[str] = _build_classes()
CLASS_INDEX: dict[str, int] = {name: i for i, name in enumerate(HAND_CLASSES)}
NUM_CLASSES = len(HAND_CLASSES)


def parse_hand(text: str) -> int:
    """Return the class index for ``AKs``, ``ako``, ``TT`` or ``AsKd``."""
    raw = text.strip()
    if len(raw) == 4:
        ranks = raw[0].upper() + raw[2].upper()
        suits = raw[1].lower() + raw[3].lower()
        if any(s not in SUITS for s in suits):
            raise ValueError(f"Invalid hand: {text!r}")
        if ranks[0] == ranks[1]:
            if suits[0] == suits[1]:
                raise ValueError(f"Duplicate card in hand: {text!r}")
            kind = ""
        else:
            kind = "s" if suits[0] == suits[1] else "o"
    elif len(raw) in (2, 3):
        ranks, kind = raw[:2].upper(), raw[2:].lower()
    else:
        raise ValueError(f"Invalid hand: {text!r}")
    if any(r not in RANKS for r in ranks):
        raise ValueError(f"Invalid hand: {text!r}")
    if RANKS.index(ranks[0]) < RANKS.index(ranks[1]):
        ranks = ranks[::-1]
    name = ranks + kind
    if name not in CLASS_INDEX:
        raise ValueError(f"Invalid hand: {text!r} (non-pairs need 's' or 'o')")
    return CLASS_INDEX[name]


@dataclass(frozen=True)
class PreflopConfig:
    stack: float = 100.0
    small_blind: float = 0.5
    big_blind: float = 1.0
    open_size: float = 2.5
    sb_open_size: float = 3.0
    threebet_ip: float = 3.0
    threebet_oop: float = 4.2
    fourbet_ip: float = 2.2
    fourbet_oop: float = 2.4
    all_in_threshold: float = 0.45
    max_flop_players: int = 3
    rake: float = 0.05
    rake_cap: float = 3.0

    def __post_init__(self) -> None:
        if not 0 < self.small_blind <= self.big_blind < self.open_size < self.stack:
            raise ValueError("Need 0 < small_blind <= big_blind < open_size < stack")
        if not self.big_blind < self.sb_open_size < self.stack:
            raise ValueError("Need big_blind < sb_open_size < stack")
        if min(self.threebet_ip, self.threebet_oop, self.fourbet_ip, self.fourbet_oop) < 2:
            raise ValueError("Raise multipliers must be at least 2")
        if self.max_flop_players not in (2, 3):
            raise ValueError("max_flop_players must be 2 or 3")
        if not 0 <= self.rake < 1 or self.rake_cap < 0:
            raise ValueError("Invalid rake")

    @staticmethod
    def load(path: str | Path) -> PreflopConfig:
        return PreflopConfig(**json.loads(Path(path).read_text(encoding="ascii")))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Node:
    """A public state. ``actor`` is -1 at terminals."""

    history: tuple[tuple[int, int], ...]
    depth: int
    invested: tuple[float, ...]
    live: tuple[int, ...]
    raises: int
    aggressor: int
    actor: int = -1
    children: dict[int, int] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.actor < 0

    @property
    def pot(self) -> float:
        return sum(self.invested)


def _raise_to(
    cfg: PreflopConfig,
    actor: int,
    invested: tuple[float, ...],
    raises: int,
    aggressor: int,
    callers: int,
) -> float:
    current = max(invested)
    in_position = aggressor >= 0 and POSTFLOP_ORDER[actor] > POSTFLOP_ORDER[aggressor]
    if raises == 0:
        target = cfg.sb_open_size if actor == SB else cfg.open_size
    elif raises == 1:
        mult = cfg.threebet_ip if in_position else cfg.threebet_oop
        target = current * (mult + callers)
    elif raises == 2:
        mult = cfg.fourbet_ip if in_position else cfg.fourbet_oop
        target = current * (mult + callers)
    else:
        return cfg.stack
    target = round(target * 2) / 2
    return cfg.stack if target >= cfg.all_in_threshold * cfg.stack else target


def build_tree(cfg: PreflopConfig) -> list[Node]:
    """Return nodes in depth-first order; node 0 is the root."""
    nodes: list[Node] = []

    def visit(
        history: tuple[tuple[int, int], ...],
        invested: tuple[float, ...],
        live: tuple[int, ...],
        raises: int,
        aggressor: int,
        queue: tuple[int, ...],
    ) -> int:
        index = len(nodes)
        node = Node(history, len(history), invested, live, raises, aggressor)
        nodes.append(node)
        current = max(invested)
        while len(live) > 1 and queue:
            actor = queue[0]
            matched = [p for p in live if p != actor and invested[p] == current and raises > 0]
            has_acted = any(p == actor for p, _ in history)
            can_call = (
                raises > 0
                and len(matched) < cfg.max_flop_players
                and (raises == 1 or has_acted or current >= cfg.stack)
            )
            can_raise = current < cfg.stack
            if can_call or can_raise:
                break
            # Table cap reached facing an all-in: folding is the only option.
            live = tuple(p for p in live if p != actor)
            node.live = live
            queue = queue[1:]
        else:
            return index

        node.actor = actor
        rest = queue[1:]
        without = tuple(p for p in live if p != actor)
        node.children[FOLD] = visit(
            history + ((actor, FOLD),), invested, without, raises, aggressor, rest
        )
        if can_call:
            paid = tuple(current if p == actor else x for p, x in enumerate(invested))
            node.children[CALL] = visit(
                history + ((actor, CALL),), paid, live, raises, aggressor, rest
            )
        if can_raise:
            target = _raise_to(cfg, actor, invested, raises, aggressor, max(0, len(matched) - 1))
            paid = tuple(target if p == actor else x for p, x in enumerate(invested))
            order = [(actor + k) % NUM_PLAYERS for k in range(1, NUM_PLAYERS)]
            node.children[RAISE] = visit(
                history + ((actor, RAISE),),
                paid,
                live,
                raises + 1,
                actor,
                tuple(p for p in order if p in live),
            )
        return index

    blinds = (0.0, 0.0, 0.0, 0.0, cfg.small_blind, cfg.big_blind)
    everyone = tuple(range(NUM_PLAYERS))
    visit((), blinds, everyone, 0, -1, everyone)
    return nodes
