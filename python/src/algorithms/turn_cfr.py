"""Reference turn-and-river solver with dense matrices.

Slow but simple: use it on small ranges to check the C++ turn solver. It shares no
evaluation code with the C++ side. Configs are the subgame JSON with four board cards.
Strategies are keyed by ``(player, key)``, where a turn key is ``"root"`` or ``"c/b500"``
and a river key is ``"turn line|river card|river line"``.
"""

from __future__ import annotations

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

RIVERS_PER_DEAL = 44  # 52 cards minus the board and both hands
Strategies = dict[tuple[int, str], np.ndarray]


def token(action: Action) -> str:
    return action.label if action.label in "cf" else f"{action.label}{action.amount}"


def turn_game(config: dict) -> RiverHoldemGame:
    """Betting rules and hands for the turn street (hand strengths are not meaningful)."""
    keys = ("board", "pot", "bet_sizes", "include_all_in", "max_raises", "oop_first_bets",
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
class _River:
    name: str
    alive: list[np.ndarray]
    compatible: list[np.ndarray]
    wins: list[np.ndarray]


@dataclass
class _Node:
    """One street's betting position plus the chips already in before this street."""

    game: RiverHoldemGame
    state: RiverState
    paid: int = 0
    prefix: str = ""
    river: _River | None = None


@dataclass
class TurnReference:
    config: dict
    regrets: Strategies = field(default_factory=dict)
    sums: Strategies = field(default_factory=dict)
    iteration: int = 0

    def __post_init__(self) -> None:
        self.turn = turn_game(self.config)
        self.weights = [np.array(w) for w in self.turn.hand_weights]
        cards = [np.array([h.cards for h in hands]) for hands in self.turn.hands]
        compatible = (cards[0][:, None, :, None] != cards[1][None, :, None, :]).all(axis=(2, 3))
        self.compatible = [compatible.astype(float), compatible.T.astype(float)]
        self.rivers = [self._river(c, cards) for c in range(52) if c not in self.turn.board]
        self._games: dict[int, RiverHoldemGame] = {}

    def _river(self, card: int, cards: list[np.ndarray]) -> _River:
        board = [*self.turn.board, card]
        alive = [(c != card).all(axis=1) for c in cards]
        ranks: list[list[tuple[int, ...]]] = [
            [evaluate_7([*hand, *board]) if ok else () for hand, ok in zip(c.tolist(), a)]
            for c, a in zip(cards, alive)
        ]
        live = self.compatible[0] * np.outer(alive[0], alive[1])
        better = np.array([[(x > y) + 0.5 * (x == y) for y in ranks[1]] for x in ranks[0]])
        wins = better * live
        return _River(card_str(card), alive, [live, live.T], [wins, (live - wins).T])

    def _river_game(self, paid: int) -> RiverHoldemGame:
        if paid not in self._games:
            bets = self.config.get("river_bet_sizes") or self.config["bet_sizes"]
            raises = self.config.get("river_raise_sizes") or bets
            stack = self.config["stack"] - paid
            self._games[paid] = RiverHoldemGame(RiverHoldemConfig(
                board=[*self.config["board"], self.rivers[0].name],
                pot=self.config["pot"] + 2 * paid,
                stacks=(stack, stack),
                bet_sizes=bets,
                oop_first_raises=raises, ip_first_raises=raises,
                oop_next_raises=raises, ip_next_raises=raises,
                include_all_in=self.config["include_all_in"],
                max_raises=self.config.get("river_max_raises", self.config["max_raises"]),
                ranges=([self._any_hand()], [self._any_hand()]),
            ))
        return self._games[paid]

    def _any_hand(self) -> str:
        """The river game is used for betting rules only, but it needs some hand."""
        used = {*self.config["board"], self.rivers[0].name}
        free = [card_str(c) for c in range(52) if card_str(c) not in used]
        return free[0] + free[1]

    def _end(self, node: _Node, player: int, reach: list[np.ndarray], mode: str) -> np.ndarray:
        state, game = node.state, node.game
        river = node.river
        pot, paid = game.pot_total(state), node.paid + state.contrib[player]
        matrix = river.compatible if river else self.compatible
        villain = reach[1 - player]
        if state.terminal_winner is not None:
            won = pot if state.terminal_winner == player else 0
            return (won - paid) * (matrix[player] @ villain)
        if river:
            return pot * (river.wins[player] @ villain) - paid * (river.compatible[player] @ villain)
        total = np.zeros(len(self.weights[player]))
        line = "/".join(state.history)
        for item in self.rivers:
            masked = [r * alive for r, alive in zip(reach, item.alive)]
            if state.contrib[player] >= self.config["stack"]:
                total += pot * (item.wins[player] @ masked[1 - player])
                total -= paid * (item.compatible[player] @ masked[1 - player])
                continue
            below = self._river_game(state.contrib[player])
            start = _Node(below, below.initial_state(), state.contrib[player],
                          f"{line}|{item.name}|", item)
            total += self._visit(start, player, masked, mode)
        return total / RIVERS_PER_DEAL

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
            child = _Node(game, game.next_state(state, action), node.paid, node.prefix, node.river)
            values.append(self._visit(child, player, below, mode))
        stacked = np.stack(values, axis=1)
        if actor != player:
            return stacked.sum(axis=1)
        if mode == "best_response":
            return stacked.max(axis=1)
        value = (stacked * strategy).sum(axis=1)
        gain = self.iteration * (stacked - value[:, None])
        self.regrets[key] = self.regrets.get(key, np.zeros(shape)) + gain
        played = self.iteration * reach[player][:, None] * strategy
        self.sums[key] = self.sums.get(key, np.zeros(shape)) + played
        return value

    def run(self, iterations: int) -> None:
        """Linear CFR with alternating updates, as in the C++ solver."""
        for _ in range(iterations):
            self.iteration += 1
            for player in (0, 1):
                root = _Node(self.turn, self.turn.initial_state())
                self._visit(root, player, list(self.weights), "train")

    def best_response_values(self) -> list[float]:
        """Chips per hand that each player's best response earns against ``sums``."""
        deals = self.weights[0] @ self.compatible[0] @ self.weights[1]
        out = []
        for player in (0, 1):
            root = _Node(self.turn, self.turn.initial_state())
            value = self._visit(root, player, list(self.weights), "best_response")
            out.append(float(self.weights[player] @ value / deals))
        return out

    def exploitability(self) -> float:
        return (sum(self.best_response_values()) - self.turn.base_pot) / 2

    def load_dump(self, players: list[dict]) -> None:
        """Replace the average strategies by a C++ dump made with ``--dump-rivers``."""
        self.sums = {}
        for player, data in enumerate(players):
            count = len(self.weights[player])
            for key, entry in data["profile"].items():
                self.sums[player, key] = np.array(entry["strategy"])
            for key, entry in data["rivers"].items():
                # Blocked hands keep zero weight, which reads as uniform and never matters.
                full = np.zeros((count, len(entry["actions"])))
                full[data["river_hands"][key.split("|")[1]]] = entry["strategy"]
                self.sums[player, key] = full
        # Both solvers must order actions identically.
        for key in ("root", "c"):
            player = 0 if key == "root" else 1
            state = self.turn.initial_state()
            if key == "c":
                state = self.turn.next_state(state, Action("c", 0))
            names = [token(a) for a in self.turn.legal_actions(state)]
            if names != players[player]["profile"][key]["actions"]:
                raise ValueError("The dump uses a different game tree")
