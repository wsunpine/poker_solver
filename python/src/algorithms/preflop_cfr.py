"""Vectorized DCFR for the six-max preflop game.

Every public node carries one 169-vector per player, and nodes are processed one
depth level at a time. Showdown pots are valued with an equity-realization model
instead of a postflop solve. That model is a heuristic, so solutions are equilibria of
the abstract game, not of full hold'em. Card removal is applied between each hero
and each opponent, but not among opponents.

With more than two players CFR has no convergence guarantee; ``best_response_gains``
measures how far a profile is from equilibrium within the abstraction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from games.preflop_holdem import (
    HAND_CLASSES,
    NUM_ACTIONS,
    NUM_CLASSES,
    NUM_PLAYERS,
    POSTFLOP_ORDER,
    RANKS,
    Node,
    PreflopConfig,
    build_tree,
)

from algorithms.preflop_equity import EquityTables, class_combo_counts


@dataclass(frozen=True)
class RealizationModel:
    """Log-odds adjustments applied to raw equity, scaled by stack-to-pot ratio.

    Hand-tuned so 100bb opening ranges look like commonly cited ones; not derived.
    """

    position: float = 0.15
    initiative: float = 0.08
    suited: float = 0.24
    offsuit: float = -0.20
    connected: float = 0.12
    small_pair: float = -0.10
    spr_scale: float = 2.0

    def depth_weight(self, spr: float) -> float:
        """0 when all-in, approaching 1 for deep stacks."""
        return round(spr / (spr + self.spr_scale), 2)

    def playability(self) -> np.ndarray:
        values = np.zeros(NUM_CLASSES)
        for i, name in enumerate(HAND_CLASSES):
            hi, lo = RANKS.index(name[0]), RANKS.index(name[1])
            if hi == lo:
                values[i] = self.small_pair * max(0, 9 - hi) / 9
            else:
                values[i] = self.suited if name[2] == "s" else self.offsuit
                values[i] += self.connected * max(-1.5, (4 - (hi - lo)) / 3)
        return values


def flop_pot(cfg: PreflopConfig, node: Node) -> float:
    return node.pot - min(cfg.rake * node.pot, cfg.rake_cap)


class PreflopSolver:
    def __init__(
        self,
        cfg: PreflopConfig,
        tables: EquityTables,
        model: RealizationModel | None = None,
    ) -> None:
        self.cfg = cfg
        self.tables = tables
        self.model = model or RealizationModel()
        self.nodes = build_tree(cfg)
        self.iterations = 0
        self._index_nodes()
        self._build_terminals()
        shape = (len(self.decisions), NUM_ACTIONS, NUM_CLASSES)
        self.regrets = np.zeros(shape, dtype=np.float32)
        self.strategy_sum = np.zeros(shape, dtype=np.float32)

    def _index_nodes(self) -> None:
        nodes = self.nodes
        self.decisions = np.array([i for i, n in enumerate(nodes) if not n.is_terminal])
        self.actors = np.array([nodes[i].actor for i in self.decisions])
        self.row_of = np.full(len(nodes), -1)
        self.row_of[self.decisions] = np.arange(len(self.decisions))
        self.legal = np.zeros((len(self.decisions), NUM_ACTIONS), dtype=bool)
        edges: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for row, index in enumerate(self.decisions):
            for action, child in nodes[index].children.items():
                self.legal[row, action] = True
                edges[nodes[index].depth, action].append((index, row, child))
        # Edges by depth and action, so parents are unique within a group and plain
        # fancy-index accumulation is safe: (parent node, decision row, child node).
        depths = sorted({depth for depth, _ in edges})
        self.levels = [
            [(a, *np.array(edges[d, a]).T) for a in range(NUM_ACTIONS) if (d, a) in edges]
            for d in depths
        ]

    def _build_terminals(self) -> None:
        terminals = [i for i, n in enumerate(self.nodes) if n.is_terminal]
        self.terminals = np.array(terminals)
        self.invested = np.array([self.nodes[i].invested for i in terminals], dtype=np.float32)
        self.fold_wins = np.array(
            [(t, self.nodes[i].live[0]) for t, i in enumerate(terminals)
             if len(self.nodes[i].live) == 1]
        ).T
        play = self.model.playability()
        removal = self.tables.combos
        equity = np.clip(self.tables.heads_up, 1e-6, 1 - 1e-6)
        log_odds = np.log(equity / (1 - equity)) + play[:, None] - play[None, :]
        base_odds = np.log(equity / (1 - equity))

        grouped: dict[tuple, list[tuple[int, int, int, float]]] = defaultdict(list)
        three: list[tuple[int, int, int, int, float]] = []
        scales = []
        for t, index in enumerate(terminals):
            node = self.nodes[index]
            if len(node.live) == 1:
                continue
            pot = flop_pot(self.cfg, node)
            weight = self.model.depth_weight((self.cfg.stack - max(node.invested)) / pot)
            order = sorted(node.live, key=lambda p: POSTFLOP_ORDER[p])
            for seat, player in enumerate(order):
                others = [p for p in order if p != player]
                last = 1 if node.aggressor == player else -1
                if len(order) == 2:
                    side = 1 if seat == 1 else -1
                    grouped[(weight, side, last)].append((t, player, others[0], pot))
                else:
                    edge = (seat - 1) * self.model.position
                    edge += self.model.initiative * (1 if last == 1 else -0.5)
                    three.append((t, player, others[0], others[1], pot))
                    scales.append(np.exp(weight * (edge + play)))

        # Heads-up kernels include card removal and conserve the pot exactly.
        self.heads_up = []
        for (weight, side, last), rows in grouped.items():
            edge = 2 * (side * self.model.position + last * self.model.initiative)
            odds = base_odds + weight * (edge + log_odds - base_odds)
            kernel = removal / (1 + np.exp(-odds))
            columns = [np.array(column) for column in zip(*rows)]
            self.heads_up.append(
                (*columns[:3], columns[3].astype(np.float32)[:, None],
                 kernel.T.astype(np.float32))
            )

        self.three_way = None
        if three:
            who, hero, first, second, pots = (np.array(x) for x in zip(*three))
            seats = np.stack([who, first], 1), np.stack([who, second], 1)
            unique, inverse = np.unique(np.concatenate(seats), axis=0, return_inverse=True)
            inverse = inverse.reshape(2, -1)
            rank = self.tables.multiway.shape[1]
            kernel = (self.tables.multiway * removal[:, None, :]).reshape(-1, NUM_CLASSES)
            scale = np.array(scales) * pots[:, None]
            self.three_way = (who, hero, unique, inverse, scale.astype(np.float32),
                              kernel.T.astype(np.float32), rank)

    # Tree passes -----------------------------------------------------------------

    def _forward(self, strategy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return own reach, and probability of each player's line given hero's class."""
        shape = (len(self.nodes), NUM_PLAYERS, NUM_CLASSES)
        reach = np.ones(shape, dtype=np.float32)
        seen = np.ones(shape, dtype=np.float32)
        removal = self.tables.combos.T
        for action, parent, row, child in (edge for level in self.levels for edge in level):
            actor = self.actors[row]
            reach[child] = reach[parent]
            seen[child] = seen[parent]
            own = reach[parent, actor] * strategy[row, action]
            reach[child, actor] = own
            seen[child, actor] = own @ removal
        return reach, seen

    @staticmethod
    def _others(seen: np.ndarray) -> np.ndarray:
        """Product over all players except each one, without dividing."""
        left = np.ones_like(seen)
        right = np.ones_like(seen)
        for p in range(1, NUM_PLAYERS):
            left[:, p] = left[:, p - 1] * seen[:, p - 1]
            right[:, -p - 1] = right[:, -p] * seen[:, -p]
        return left * right

    def _terminal_values(self, reach: np.ndarray, seen: np.ndarray) -> np.ndarray:
        reach, seen = reach[self.terminals], seen[self.terminals]
        others = self._others(seen)
        values = -self.invested[:, :, None] * others
        t, winner = self.fold_wins
        pots = self.invested[t].sum(axis=1)[:, None]
        values[t, winner] += pots * others[t, winner]
        for t, player, other, pot, kernel in self.heads_up:
            folded = seen[t]
            folded[np.arange(len(t)), player] = 1
            folded[np.arange(len(t)), other] = 1
            values[t, player] += pot * folded.prod(axis=1) * (reach[t, other] @ kernel)
        if self.three_way is not None:
            t, player, unique, inverse, scale, kernel, rank = self.three_way
            parts = reach[unique[:, 0], unique[:, 1]] @ kernel
            parts = parts.reshape(len(unique), NUM_CLASSES, rank)
            share = np.einsum("tir,tir->ti", parts[inverse[0]], parts[inverse[1]])
            folded = seen[t]
            rows = np.arange(len(t))
            for seat in (player, unique[inverse[0], 1], unique[inverse[1], 1]):
                folded[rows, seat] = 1
            values[t, player] += scale * folded.prod(axis=1) * np.maximum(share, 0)
        return values

    def _backward(
        self, strategy: np.ndarray, terminal: np.ndarray, best_response: bool = False
    ) -> np.ndarray:
        """Counterfactual values; the actor maximizes when ``best_response`` is set."""
        values = np.zeros((len(self.nodes), NUM_PLAYERS, NUM_CLASSES), dtype=np.float32)
        values[self.terminals] = terminal
        # Every decision node can fold, so -inf never survives the maximum.
        start = -np.inf if best_response else 0.0
        own = np.full((len(self.decisions), NUM_CLASSES), start, dtype=np.float32)
        for level in reversed(self.levels):
            for action, parent, row, child in level:
                values[parent] += values[child]
                value = values[child, self.actors[row]]
                if best_response:
                    own[row] = np.maximum(own[row], value)
                else:
                    own[row] += value * strategy[row, action]
            _, parent, row, _ = level[0]
            values[parent, self.actors[row]] = own[row]
        return values

    def action_values(self, values: np.ndarray) -> np.ndarray:
        """Actor's counterfactual value for each action, zero where illegal."""
        out = np.zeros_like(self.regrets)
        for action, _, row, child in (edge for level in self.levels for edge in level):
            out[row, action] = values[child, self.actors[row]]
        return out

    # Training --------------------------------------------------------------------

    def _normalize(self, weights: np.ndarray) -> np.ndarray:
        total = weights.sum(axis=1, keepdims=True)
        uniform = (self.legal / self.legal.sum(axis=1, keepdims=True))[:, :, None]
        return np.where(
            total > 0, weights / np.where(total > 0, total, 1), uniform
        ).astype(np.float32)

    def current_strategy(self) -> np.ndarray:
        return self._normalize(np.maximum(self.regrets, 0))

    def average_strategy(self) -> np.ndarray:
        return self._normalize(self.strategy_sum)

    def run(self, iterations: int) -> None:
        for _ in range(iterations):
            self.iterations += 1
            t = self.iterations
            strategy = self.current_strategy()
            reach, seen = self._forward(strategy)
            values = self._backward(strategy, self._terminal_values(reach, seen))
            regret = self.action_values(values)
            regret -= values[self.decisions, self.actors][:, None]
            regret *= self.legal[:, :, None]
            # DCFR discounts: alpha=1.5, beta=0, gamma=2.
            positive = t**1.5 / (t**1.5 + 1)
            self.regrets *= np.where(self.regrets > 0, np.float32(positive), np.float32(0.5))
            self.regrets += regret
            self.strategy_sum *= (t / (t + 1)) ** 2
            self.strategy_sum += reach[self.decisions, self.actors][:, None] * strategy

    # Evaluation ------------------------------------------------------------------

    def best_response_gains(self, strategy: np.ndarray) -> np.ndarray:
        """Per player: big blinds per hand gained by a unilateral best response."""
        terminal = self._terminal_values(*self._forward(strategy))
        played = self._backward(strategy, terminal)[0]
        best = self._backward(strategy, terminal, best_response=True)[0]
        return (best - played) @ (class_combo_counts() / 1326.0)

    def player_values(self, strategy: np.ndarray) -> np.ndarray:
        terminal = self._terminal_values(*self._forward(strategy))
        return self._backward(strategy, terminal)[0] @ (class_combo_counts() / 1326.0)

    def action_evs(self, strategy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return action EVs relative to folding, and P(opponents reach the node).

        Hero continues with a best response, because the average strategy is noise in
        spots that hero's own strategy never reaches.
        """
        reach, seen = self._forward(strategy)
        terminal = self._terminal_values(reach, seen)
        values = self._backward(strategy, terminal, best_response=True)
        arrival = self._others(seen[self.decisions])[np.arange(len(self.decisions)), self.actors]
        invested = np.array(
            [self.nodes[i].invested[self.nodes[i].actor] for i in self.decisions],
            dtype=np.float32,
        )
        evs = self.action_values(values) / np.maximum(arrival, 1e-20)[:, None]
        evs = (evs + invested[:, None, None]) * self.legal[:, :, None]
        return evs, arrival
