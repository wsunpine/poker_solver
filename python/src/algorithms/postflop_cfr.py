"""Reference solver for a flop or turn and all later streets, with dense matrices.

Slow but simple: use it on small games to check the C++ postflop solver. It shares no
evaluation code with the C++ side. Configs are the subgame JSON with three or four board
cards. Strategies are keyed by ``(player, key)``: ``"root"`` or ``"c/b500"`` on the first
street and ``"line|card|line"`` on later ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from games.river_holdem import (
    Action,
    RiverHoldemConfig,
    RiverHoldemGame,
    RiverState,
    card_str,
    evaluate_7,
)

Strategies = dict[tuple[int, str], np.ndarray]


def token(action: Action) -> str:
    return action.label if action.label in "cf" else f"{action.label}{action.amount}"


def first_street(config: dict) -> RiverHoldemGame:
    """Betting rules and hands for the first street (hand strengths are not meaningful)."""
    keys = ("board", "pot", "bet_sizes", "include_all_in", "all_in_spr", "max_raises", "oop_first_bets",
            "ip_first_bets", "oop_first_raises", "ip_first_raises", "oop_next_raises",
            "ip_next_raises")
    first, second = config["players"]
    return RiverHoldemGame(RiverHoldemConfig(
        **{k: config[k] for k in keys if k in config},
        stacks=(config["stack"], config["stack"]),
        ranges=(first["hands"], second["hands"]),
        range_weights=(first["weights"], second["weights"]),
    ))


@dataclass
class _Deal:
    """A board, with matrices over [player][hand, opponent hand]."""

    board: tuple[int, ...]
    alive: list[np.ndarray]
    compatible: list[np.ndarray]
    wins: list[np.ndarray] | None  # river only


@dataclass
class _Node:
    """One street's betting position plus the chips already in before this street."""

    game: RiverHoldemGame
    state: RiverState
    deal: _Deal
    paid: int = 0
    prefix: str = ""


@dataclass
class PostflopReference:
    config: dict
    regrets: Strategies = field(default_factory=dict)
    sums: Strategies = field(default_factory=dict)
    iteration: int = 0

    def __post_init__(self) -> None:
        self.game = first_street(self.config)
        self.weights = [np.array(w) for w in self.game.hand_weights]
        self._cards = [np.array([h.cards for h in hands]) for hands in self.game.hands]
        pairs = self._cards[0][:, None, :, None] != self._cards[1][None, :, None, :]
        self._disjoint = pairs.all(axis=(2, 3)).astype(float)
        self._deals: dict[tuple[int, ...], _Deal] = {}
        self._games: dict[tuple[int, int], RiverHoldemGame] = {}
        self.root = self._deal(tuple(self.game.board))

    def _deal(self, board: tuple[int, ...]) -> _Deal:
        key = tuple(sorted(board))
        if key not in self._deals:
            alive = [(~np.isin(c, board)).all(axis=1) for c in self._cards]
            live = self._disjoint * np.outer(alive[0], alive[1])
            wins = None
            if len(board) == 5:
                ranks: list[list[tuple[int, ...]]] = [
                    [evaluate_7([*hand, *board]) if ok else () for hand, ok in zip(c.tolist(), a)]
                    for c, a in zip(self._cards, alive)
                ]
                better = np.array(
                    [[(x > y) + 0.5 * (x == y) for y in ranks[1]] for x in ranks[0]]
                ) * live
                wins = [better, (live - better).T]
            self._deals[key] = _Deal(key, alive, [live, live.T], wins)
        return self._deals[key]

    def _later_game(self, street: int, paid: int) -> RiverHoldemGame:
        """Betting rules for the turn (4) or river (5) after ``paid`` chips each."""
        if (street, paid) not in self._games:
            name = "turn" if street == 4 else "river"
            bets = self.config.get(f"{name}_bet_sizes") or self.config["bet_sizes"]
            raises = self.config.get(f"{name}_raise_sizes") or bets
            stack = self.config["stack"] - paid
            # Only the rules are used, so any five cards and any hand will do.
            self._games[street, paid] = RiverHoldemGame(RiverHoldemConfig(
                board=["2c", "3c", "4c", "5c", "7c"],
                pot=self.config["pot"] + 2 * paid,
                stacks=(stack, stack),
                bet_sizes=bets,
                oop_first_raises=raises, ip_first_raises=raises,
                oop_next_raises=raises, ip_next_raises=raises,
                include_all_in=self.config["include_all_in"],
                all_in_spr=self.config.get("all_in_spr", math.inf),
                max_raises=self.config.get(f"{name}_max_raises", self.config["max_raises"]),
                ranges=(["AhAd"], ["AhAd"]),
            ))
        return self._games[street, paid]

    def _end(self, node: _Node, player: int, reach: list[np.ndarray], mode: str) -> np.ndarray:
        state = node.state
        pot, paid = node.game.pot_total(state), node.paid + state.contrib[player]
        live = node.deal.compatible[player] @ reach[1 - player]
        if state.terminal_winner is not None:
            return ((pot if state.terminal_winner == player else 0) - paid) * live
        return self._runout(node, player, reach, mode, pot, paid)

    def _runout(
        self, node: _Node, player: int, reach: list[np.ndarray], mode: str, pot: int, paid: int
    ) -> np.ndarray:
        """Show down on the river; otherwise average over every next card."""
        deal = node.deal
        if deal.wins is not None:
            villain = reach[1 - player]
            return pot * (deal.wins[player] @ villain) - paid * (deal.compatible[player] @ villain)
        total = np.zeros(len(self.weights[player]))
        line = "/".join(node.state.history)
        for card in range(52):
            if card in deal.board:
                continue
            below = self._deal((*deal.board, card))
            masked = [r * alive for r, alive in zip(reach, below.alive)]
            prefix = f"{node.prefix}{line}|{card_str(card)}|"
            if paid >= self.config["stack"]:
                start = _Node(node.game, node.state, below, paid, prefix)
                total += self._runout(start, player, masked, mode, pot, paid)
            else:
                game = self._later_game(len(below.board), paid)
                start = _Node(game, game.initial_state(), below, paid, prefix)
                total += self._visit(start, player, masked, mode)
        return total / (52 - len(deal.board) - 4)

    def _visit(self, node: _Node, player: int, reach: list[np.ndarray], mode: str) -> np.ndarray:
        state, game = node.state, node.game
        actor = state.player
        if actor is None:
            return self._end(node, player, reach, mode)
        actions = game.legal_actions(state)
        key = (actor, node.prefix + ("/".join(state.history) or "root"))
        shape = (len(self.weights[actor]), len(actions))
        source = self.regrets if mode == "train" else self.sums
        weights = np.maximum(source.get(key, np.zeros(shape)), 0)
        total = weights.sum(axis=1, keepdims=True)
        strategy = np.where(total > 0, weights / np.where(total > 0, total, 1), 1 / len(actions))

        values = []
        for a, action in enumerate(actions):
            below = list(reach)
            if actor != player or mode == "train":
                below[actor] = reach[actor] * strategy[:, a]
            child = _Node(game, game.next_state(state, action), node.deal, node.paid, node.prefix)
            values.append(self._visit(child, player, below, mode))
        stacked = np.stack(values, axis=1)
        if actor != player:
            return stacked.sum(axis=1)
        if mode == "best_response":
            return stacked.max(axis=1)
        value = (stacked * strategy).sum(axis=1)
        # DCFR discounts with alpha 1.5, beta 0 and gamma 3.
        past = self.iteration - 1
        old = self.regrets.get(key, np.zeros(shape))
        old = old * np.where(old > 0, past**1.5 / (past**1.5 + 1), 0.5)
        self.regrets[key] = old + stacked - value[:, None]
        kept = self.sums.get(key, np.zeros(shape)) * (past / self.iteration) ** 3
        self.sums[key] = kept + reach[player][:, None] * strategy
        return value

    def run(self, iterations: int) -> None:
        """DCFR with alternating updates, as in the C++ solver."""
        for _ in range(iterations):
            self.iteration += 1
            for player in (0, 1):
                root = _Node(self.game, self.game.initial_state(), self.root)
                self._visit(root, player, list(self.weights), "train")

    def best_response_values(self) -> list[float]:
        """Chips per hand that each player's best response earns against ``sums``."""
        deals = self.weights[0] @ self._disjoint @ self.weights[1]
        out = []
        for player in (0, 1):
            root = _Node(self.game, self.game.initial_state(), self.root)
            value = self._visit(root, player, list(self.weights), "best_response")
            out.append(float(self.weights[player] @ value / deals))
        return out

    def exploitability(self) -> float:
        return (sum(self.best_response_values()) - self.game.base_pot) / 2

    def load_dump(self, players: list[dict]) -> None:
        """Replace the average strategies by a C++ dump made with ``--dump-later``."""
        self.sums = {}
        for player, data in enumerate(players):
            count = len(self.weights[player])
            for key, entry in data["profile"].items():
                self.sums[player, key] = np.array(entry["strategy"])
            for key, entry in data["later"].items():
                # Blocked hands keep zero weight, which reads as uniform and never matters.
                full = np.zeros((count, len(entry["actions"])))
                full[entry["hands"]] = entry["strategy"]
                self.sums[player, key] = full
        # Both solvers must order actions identically.
        for key in ("root", "c"):
            player = 0 if key == "root" else 1
            state = self.game.initial_state()
            if key == "c":
                state = self.game.next_state(state, Action("c", 0))
            names = [token(a) for a in self.game.legal_actions(state)]
            if names != players[player]["profile"][key]["actions"]:
                raise ValueError("The dump uses a different game tree")
