"""Advice from a solved heads-up flop, turn or river subgame.

River profiles come from the Python trainer or the C++ ``--dump-strategy`` file. Values
are computed here with dense matrices, so the exploitability is an independent check of
the solver that produced the profile. Flop and turn profiles carry EVs computed by the C++
solver, because those depend on every later strategy.
Player 0 is out of position. Amounts are in the game's integer chips. No rake.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from games.river_holdem import (
    RANKS,
    SUITS,
    Action,
    RiverHoldemGame,
    RiverState,
    all_hole_cards,
    card_str,
    parse_hand,
)

from algorithms.preflop_equity import evaluate

Profile = dict[int, dict[str, tuple[list[str], np.ndarray]]]
IN_RANGE = 0.01  # below this own reach, average frequencies are noise


def _class_combos(name: str) -> list[str]:
    hi, lo, kind = name[0], name[1], name[2:]
    out = []
    for i, a in enumerate(SUITS):
        for j, b in enumerate(SUITS):
            if hi == lo and i >= j:
                continue
            if (kind == "s" and a != b) or (kind == "o" and a == b):
                continue
            out.append(hi + a + lo + b)
    return out


def _canonical(hand: str) -> str:
    low, high = parse_hand(hand)
    return card_str(low) + card_str(high)


def parse_range(text: str) -> dict[str, float]:
    """Parse ``"TT+, A2s+, KQo:0.5, AsKd"`` into canonical combo weights.

    Classes without ``s`` or ``o`` mean both. Later entries override earlier ones.
    ``random`` is every hand.
    """
    out: dict[str, float] = {}
    for token in text.replace("\n", ",").split(","):
        token = token.strip()
        if not token:
            continue
        name, _, weight_text = token.partition(":")
        name = name.strip()
        weight = float(weight_text) if weight_text else 1.0
        if not 0 <= weight < float("inf"):
            raise ValueError(f"Invalid weight in {token!r}")
        if name.lower() == "random":
            combos = [card_str(a) + card_str(b) for a, b in all_hole_cards([])]
        elif len(name) == 4 and not name.endswith("+"):
            combos = [name[0].upper() + name[1].lower() + name[2].upper() + name[3].lower()]
        else:
            combos = [c for item in _expand(name) for c in _class_combos(item)]
        for combo in combos:
            out[_canonical(combo)] = weight
    if not any(out.values()):
        raise ValueError("Range is empty")
    return out


def _expand(name: str) -> list[str]:
    plus = name.endswith("+")
    body = name.rstrip("+")
    ranks, kind = body[:2].upper(), body[2:].lower()
    valid = len(ranks) == 2 and all(r in RANKS for r in ranks) and kind in ("", "s", "o")
    if not valid or (ranks[0] == ranks[1] and kind):
        raise ValueError(f"Invalid range entry: {name!r}")
    hi, lo = sorted((RANKS.index(r) for r in ranks), reverse=True)
    if not plus:
        return [RANKS[hi] + RANKS[lo] + kind]
    if hi == lo:
        return [r * 2 for r in RANKS[hi:]]
    return [RANKS[hi] + r + kind for r in RANKS[lo:hi]]


def class_range(names: list[str], weights: np.ndarray, minimum: float = 0.005) -> dict[str, float]:
    """Expand per-class weights, e.g. from the preflop solver, into combos."""
    return {
        _canonical(combo): float(weight)
        for name, weight in zip(names, weights)
        if weight >= minimum
        for combo in _class_combos(name)
    }


def same_class(hand: str) -> list[str]:
    """Every combo of the hand's class, e.g. all four AKs for ``AsKs``."""
    kind = "" if hand[0] == hand[2] else "s" if hand[1] == hand[3] else "o"
    return [_canonical(c) for c in _class_combos(hand[0] + hand[2] + kind)]


def action_token(action: Action) -> str:
    return action.label if action.label in "cf" else f"{action.label}{action.amount}"


class RiverAnalyzer:
    street = "river"

    def __init__(self, game: RiverHoldemGame, profile: Profile) -> None:
        self.game = game
        self.profile = profile
        self.weights = [np.array(w) for w in game.hand_weights]
        cards = [np.array([hand.cards for hand in hands]) for hands in game.hands]
        compatible = (cards[0][:, None, :, None] != cards[1][None, :, None, :]).all(axis=(2, 3))
        # Matrices are [player][hand, opponent hand].
        self.compatible = [compatible.astype(float), compatible.T.astype(float)]
        self._prepare()
        if self.weights[0] @ self.compatible[0] @ self.weights[1] <= 0:
            raise ValueError("The two ranges have no compatible hands")

    def _prepare(self) -> None:
        hands = self.game.hands
        order = {s: i for i, s in enumerate(sorted({h.strength for hs in hands for h in hs}))}
        strength = [np.array([order[h.strength] for h in side]) for side in hands]
        compatible = self.compatible[0]
        wins = (np.sign(strength[0][:, None] - strength[1][None, :]) + 1) / 2 * compatible
        self.wins = [wins, (compatible - wins).T]

    def equity_row(self, player: int, row: int) -> np.ndarray:
        """Showdown equity of one hand against each opposing hand, zero if they clash."""
        return self.wins[player][row]

    def strategy(self, state: RiverState) -> np.ndarray:
        """Strategy at a node as [hand, action], ordered like ``legal_actions``."""
        assert state.player is not None
        names, matrix = self.profile[state.player][self.game.infoset_key(state, state.player)]
        tokens = [action_token(a) for a in self.game.legal_actions(state)]
        if set(names) != set(tokens):
            raise ValueError(f"Strategy actions {names} do not match the game tree {tokens}")
        return np.asarray(matrix)[:, [names.index(t) for t in tokens]]

    def best_response(self, player: int, state: RiverState, reach: np.ndarray) -> np.ndarray:
        """Chip values for each of ``player``'s hands, weighted by opponent reach."""
        if state.player is None:
            pot, paid = self.game.pot_total(state), state.contrib[player]
            live = self.compatible[player] @ reach
            if state.terminal_winner is not None:
                return ((pot if state.terminal_winner == player else 0) - paid) * live
            return pot * (self.wins[player] @ reach) - paid * live
        children = [self.game.next_state(state, a) for a in self.game.legal_actions(state)]
        if state.player == player:
            return np.max([self.best_response(player, c, reach) for c in children], axis=0)
        strategy = self.strategy(state)
        return np.sum(
            [self.best_response(player, c, reach * strategy[:, a]) for a, c in enumerate(children)],
            axis=0,
        )

    def exploitability(self) -> float:
        """Average chips per hand a best response gains, as the C++ solver reports it."""
        root = self.game.initial_state()
        total = sum(
            self.weights[p] @ self.best_response(p, root, self.weights[1 - p]) for p in (0, 1)
        )
        deals = self.weights[0] @ self.compatible[0] @ self.weights[1]
        return float((total / deals - self.game.base_pot) / 2)

    def action_evs(self, state: RiverState, row: int, villain: np.ndarray) -> np.ndarray:
        """Chips that one hand wins from this point on, for each action."""
        hero = state.player
        assert hero is not None
        live = self.compatible[hero][row] @ villain
        children = [self.game.next_state(state, a) for a in self.game.legal_actions(state)]
        values = [self.best_response(hero, child, villain)[row] for child in children]
        return np.array(values) / live + state.contrib[hero]

    def reaches(self, tokens: list[str]) -> tuple[RiverState, list[np.ndarray]]:
        state = self.game.initial_state()
        reach = [w.copy() for w in self.weights]
        for token in tokens:
            actions = self.game.legal_actions(state)
            names = [action_token(a) for a in actions]
            if token not in names:
                raise ValueError(f"Action {token!r} is not available; options: {names}")
            index = names.index(token)
            assert state.player is not None
            reach[state.player] *= self.strategy(state)[:, index]
            state = self.game.next_state(state, actions[index])
        return state, reach


class EarlyStreetAnalyzer(RiverAnalyzer):
    """A solved flop or turn. ``evs`` has the same keys and layout as ``profile``."""

    def __init__(
        self, game: RiverHoldemGame, profile: Profile, evs: Profile, exploitability: float
    ) -> None:
        self.evs = evs
        self._exploitability = exploitability
        self.street = "flop" if len(game.board) == 3 else "turn"
        super().__init__(game, profile)

    def _prepare(self) -> None:
        pass  # equities depend on the runout and are computed per hand instead

    def equity_row(self, player: int, row: int) -> np.ndarray:
        """Average equity over every runout that neither hand blocks."""
        # preflop_equity numbers cards 4 * rank + suit; this module uses 13 * suit + rank.
        def recode(cards: np.ndarray) -> np.ndarray:
            return cards % 13 * 4 + cards // 13

        hero = np.array(self.game.hands[player][row].cards)
        villains = np.array([h.cards for h in self.game.hands[1 - player]])
        board = np.array(self.game.board)
        deck = [c for c in range(52) if c not in {*board.tolist(), *hero.tolist()}]
        runouts = np.array(list(combinations(deck, 5 - len(board))))
        boards = np.concatenate([np.tile(board, (len(runouts), 1)), runouts], axis=1)
        mine = evaluate(recode(np.concatenate([np.tile(hero, (len(boards), 1)), boards], axis=1)))
        out = np.zeros(len(villains))
        for i in np.flatnonzero(self.compatible[player][row]):
            live = (runouts[:, :, None] != villains[i]).all(axis=(1, 2))
            other = np.tile(villains[i], (int(live.sum()), 1))
            theirs = evaluate(recode(np.concatenate([other, boards[live]], axis=1)))
            out[i] = ((np.sign(mine[live] - theirs) + 1) / 2).mean()
        return out

    def action_evs(self, state: RiverState, row: int, villain: np.ndarray) -> np.ndarray:
        assert state.player is not None
        names, matrix = self.evs[state.player][self.game.infoset_key(state, state.player)]
        tokens = [action_token(a) for a in self.game.legal_actions(state)]
        return np.asarray(matrix)[row, [names.index(t) for t in tokens]]

    def exploitability(self) -> float:
        """As reported by the C++ solver."""
        return self._exploitability

    def final_ranges(self, tokens: list[str]) -> list[dict[str, float]]:
        """Both ranges after a line that ends the street, as combo weights."""
        out = []
        for hands, reach in zip(self.game.hands, self.reaches(tokens)[1]):
            if reach.max() <= 0:
                raise ValueError("A player never takes this line in the solution")
            scaled = reach / reach.max()
            out.append({
                card_str(h.cards[0]) + card_str(h.cards[1]): float(w)
                for h, w in zip(hands, scaled)
                if w > 1e-4
            })
        return out


@dataclass
class PostflopAdvice:
    state: RiverState
    actions: list[Action]
    frequencies: np.ndarray
    evs: np.ndarray  # chips from this point on, so folding is 0
    range_frequencies: np.ndarray
    equity: float
    in_range: bool
    best: int
    to_call: int
    pot: int
    fold_to_bet: np.ndarray  # opponent's folding frequency after each bet or raise, else nan
    equity_when_called: np.ndarray

    def loss(self, action: int) -> float:
        return float(self.evs.max() - self.evs[action])

    def risk(self, action: int) -> int:
        chosen = self.actions[action]
        return chosen.amount if chosen.label != "r" else self.to_call + chosen.amount


def advise(analyzer: RiverAnalyzer, hand: str, tokens: list[str]) -> PostflopAdvice:
    """Advise the player to act after ``tokens`` (the solver's action names)."""
    game = analyzer.game
    state, reach = analyzer.reaches(tokens)
    if state.player is None:
        raise ValueError("The hand is already over")
    hero = state.player
    cards = parse_hand(hand)
    row = next((i for i, h in enumerate(game.hands[hero]) if h.cards == cards), None)
    if row is None:
        raise ValueError(f"{hand} is not in the range or uses a board card")
    villain = reach[1 - hero]
    compatible, wins = analyzer.compatible[hero], analyzer.equity_row(hero, row)
    live = compatible @ villain
    if live[row] <= 1e-12:
        raise ValueError("The opponent never takes this line in the solution")

    actions = game.legal_actions(state)
    strategy = analyzer.strategy(state)
    values = analyzer.action_evs(state, row, villain)
    folds, called = [], []
    for action in actions:
        child = game.next_state(state, action)
        if action.label not in "br":
            folds.append(np.nan)
            called.append(np.nan)
            continue
        names = [a.label for a in game.legal_actions(child)]
        keep = villain * (1 - analyzer.strategy(child)[:, names.index("f")])
        kept = compatible[row] @ keep
        folds.append(1 - kept / live[row])
        called.append(wins @ keep / kept if kept > 1e-12 else np.nan)

    frequencies = strategy[row]
    in_range = bool(reach[hero][row] / analyzer.weights[hero][row] >= IN_RANGE)
    mass = reach[hero] * live
    return PostflopAdvice(
        state=state,
        actions=actions,
        frequencies=frequencies,
        evs=values,
        range_frequencies=mass @ strategy / mass.sum() if mass.sum() > 0 else strategy.mean(axis=0),
        equity=float(wins @ villain / live[row]),
        in_range=in_range,
        best=int(np.argmax(frequencies if in_range else values)),
        to_call=max(state.contrib) - state.contrib[hero],
        pot=game.pot_total(state),
        fold_to_bet=np.array(folds),
        equity_when_called=np.array(called),
    )
