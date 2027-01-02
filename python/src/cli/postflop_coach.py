"""Heads-up turn and river coach: solve a spot with the C++ solver and explain the best play.

Four board cards solve the turn, including every river. Five solve the river. For a river
spot, ``--turn-actions`` first solves the turn and narrows both ranges by that line.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from algorithms import postflop_advice as pa
from algorithms import preflop_advice
from games.preflop_holdem import HAND_CLASSES
from games.river_holdem import Action, RiverHoldemConfig, RiverHoldemGame, card_str, parse_hand

from cli import preflop_coach

ROOT = Path(__file__).resolve().parents[3]
CHIPS = 100  # per big blind
HERO_WEIGHT = 1e-4  # added when hero's hand is outside the given range
CLOSE = 0.01  # of the pot
TURN_ITERATIONS = 2000
# Defaults by street: accuracy in percent of the pot, and bet sizes as pot fractions.
ACCURACY = {"turn": 0.5, "river": 0.3}
BETS = {"turn": [0.33, 0.75, 1.5], "river": [0.33, 0.75, 1.5]}
RIVER_BETS = [0.5, 1.0]  # inside a turn solve
Range = dict[str, float]
Text = dict[str, str]


@dataclass
class Line:
    """Actions so far, plus the exact sizes to add to the betting tree."""

    tokens: list[str] = field(default_factory=list)
    described: list[Action] = field(default_factory=list)
    first_bets: list[list[float]] = field(default_factory=lambda: [[], []])
    first_raises: list[list[float]] = field(default_factory=lambda: [[], []])
    next_raises: list[list[float]] = field(default_factory=lambda: [[], []])
    paid: list[int] = field(default_factory=lambda: [0, 0])


def parse_line(text: str, pot: int, stack: int, closed: bool = False) -> Line:
    """Parse ``"x b6 r20"``: check, bet 6bb, raise to 20bb total.

    With ``closed`` the line must end the street with a call or a second check.
    """
    line = Line()
    paid = line.paid
    player = raises = 0
    ended = False
    for token in text.lower().replace(",", " ").split():
        if ended:
            raise ValueError(f"{token!r}: the street is already over")
        code, size = token[0], token[1:]
        owed = max(paid) - paid[player]
        if token in ("x", "c"):
            if (token == "x") != (owed == 0):
                raise ValueError(f"{token!r} is not possible here")
            ended = owed > 0 or len(line.tokens) == 1
            if ended and not closed:
                raise ValueError("The street is already over")
            paid[player] += owed
            line.tokens.append("c")
            line.described.append(Action("c"))
        elif code in "br" and size:
            if (code == "b") != (owed == 0):
                raise ValueError(f"{token!r}: use b for a bet and r for a raise")
            total = round(float(size) * CHIPS)
            amount = total - max(paid)
            if amount <= 0 or total > stack:
                raise ValueError(f"{token!r} is not a legal size")
            sizes = (line.first_bets, line.first_raises, line.next_raises)[min(raises, 2)]
            sizes[player].append(amount / (pot + sum(paid) + owed))
            paid[player] = total
            raises += 1
            line.tokens.append(f"{code}{amount}")
            line.described.append(Action(code, total))
        else:
            raise ValueError(f"Cannot read action {token!r}; use x, b<bb> or r<bb total>")
        player = 1 - player
    if closed and not ended:
        raise ValueError("The turn line must end with a call or two checks")
    return line


def build_config(
    board: list[str], pot: int, stack: int, ranges: list[Range], line: Line,
    bets: list[float], raises: list[float],
) -> dict:
    """Subgame JSON understood by both the Python and the C++ solver."""
    players = []
    for item in ranges:
        kept = {
            hand: weight for hand, weight in item.items()
            if weight > 0 and not {hand[:2], hand[2:]} & set(board)
        }
        if not kept:
            raise ValueError("A range has no hands left on this board")
        players.append({"hands": list(kept), "weights": list(kept.values())})
    config: dict = {
        "board": board, "pot": pot, "stack": stack, "bet_sizes": bets,
        "include_all_in": True, "max_raises": 3, "players": players,
    }
    if len(board) == 4:
        config.update(river_bet_sizes=RIVER_BETS, river_raise_sizes=raises, river_max_raises=3)
    for player, seat in enumerate(("oop", "ip")):
        config[f"{seat}_first_bets"] = bets + line.first_bets[player]
        config[f"{seat}_first_raises"] = raises + line.first_raises[player]
        config[f"{seat}_next_raises"] = raises + line.next_raises[player]
    return config


def build_game(config: dict) -> RiverHoldemGame:
    skip = ("players", "stack", "river_bet_sizes", "river_raise_sizes", "river_max_raises")
    options = {k: v for k, v in config.items() if k not in skip}
    first, second = config["players"]
    return RiverHoldemGame(RiverHoldemConfig(
        **options,
        stacks=(config["stack"], config["stack"]),
        ranges=(first["hands"], second["hands"]),
        range_weights=(first["weights"], second["weights"]),
    ))


def solve(config: dict, solver: Path, accuracy: float) -> pa.RiverAnalyzer:
    """Run the C++ solver until exploitability is ``accuracy`` percent of the pot."""
    if not solver.exists():
        raise OSError(
            f"{solver} not found. Build it with: "
            "cmake -S cpp -B cpp/build && cmake --build cpp/build -j"
        )
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "game.json", Path(folder) / "strategy.json"
        source.write_text(json.dumps(config), encoding="ascii")
        command = [
            str(solver), "--config", str(source), "--algo", "lcfr",
            "--target-exp", str(config["pot"] * accuracy / 100), "--dump-strategy", str(target),
        ]
        is_turn = len(config["board"]) == 4
        if is_turn:
            command += ["--iters", str(TURN_ITERATIONS)]
        run = subprocess.run(command, capture_output=True, text=True, check=False)
        if run.returncode or not target.exists():
            raise OSError(f"Solver failed: {run.stderr.strip() or run.stdout.strip()}")
        players = json.loads(target.read_text(encoding="ascii"))["players"]
    game = build_game(config)
    for hands, player in zip(game.hands, players):
        if [card_str(h.cards[0]) + card_str(h.cards[1]) for h in hands] != player["hands"]:
            raise ValueError("Solver returned a different hand order")

    def table(name: str) -> pa.Profile:
        return {
            p: {k: (v["actions"], np.array(v[name])) for k, v in player["profile"].items()}
            for p, player in enumerate(players)
        }

    if is_turn:
        reported = run.stdout.rsplit("exploitability_chips=", 1)[1].split()[0]
        return pa.TurnAnalyzer(game, table("strategy"), table("evs"), float(reported))
    return pa.RiverAnalyzer(game, table("strategy"))


def narrow_by_turn(
    ranges: list[Range], board: list[str], pot: int, stack: int, actions: str,
    args: argparse.Namespace,
) -> tuple[list[Range], int, int]:
    """Solve the turn and return the ranges, pot and stack that reach the river."""
    line = parse_line(actions, pot, stack, closed=True)
    paid = line.paid[0]
    if paid >= stack:
        raise ValueError("Both players are all-in on the turn; there is no river decision")
    config = build_config(
        board, pot, stack, ranges, line, args.bet_sizes or BETS["turn"], args.raise_sizes
    )
    analyzer = solve(config, args.solver, args.accuracy or ACCURACY["turn"])
    assert isinstance(analyzer, pa.TurnAnalyzer)
    return analyzer.final_ranges(line.tokens), pot + 2 * paid, stack - paid


def load_ranges(args: argparse.Namespace) -> list[Range]:
    if args.preflop:
        rows = preflop_advice.flop_ranges(preflop_coach.get_solution(args), args.preflop)
        return [pa.class_range(HAND_CLASSES, weights) for _, weights in rows]
    if not (args.oop_range and args.ip_range):
        raise ValueError("Give --preflop, or both --oop-range and --ip-range")
    return [
        pa.parse_range(Path(t[1:]).read_text(encoding="utf-8") if t[0] == "@" else t)
        for t in (args.oop_range, args.ip_range)
    ]


def bb(chips: float) -> str:
    return f"{chips / CHIPS:.4g}"


def name_action(advice: pa.PostflopAdvice, index: int, stack: int, text: Text) -> str:
    action = advice.actions[index]
    if action.label == "f":
        return text["fold"]
    if action.label == "c":
        return text["call"] if advice.to_call else text["check"]
    total = max(advice.state.contrib) + action.amount
    if total >= stack:
        return f"{text['allin']} {bb(total)}bb"
    if action.label == "r":
        return f"{text['raise_to']} {bb(total)}bb"
    return f"{text['bet']} {bb(total)}bb ({100 * action.amount / advice.pot:.0f}%)"


def format_advice(
    advice: pa.PostflopAdvice, line: Line, analyzer: pa.RiverAnalyzer, hand: str, text: Text
) -> list[str]:
    game = analyzer.game
    stack = game.stacks[0]
    names = [name_action(advice, i, stack, text) for i in range(len(advice.actions))]
    verbs = {"c": "check", "b": "bet", "r": "raise_to"}
    history = [
        text[verbs[a.label]] + (f" {bb(a.amount)}bb" if a.amount else "") for a in line.described
    ]
    hero = advice.state.player
    out = [
        text["header"].format(
            hero=text["seat_ip" if hero else "seat_oop"], hand=hand,
            board=" ".join(game.config.board), pot=bb(game.base_pot), stack=bb(stack),
            line=" -> ".join(history) or text["opening"],
        ),
        text["accuracy_" + analyzer.street].format(value=100 * analyzer.exploitability() / game.base_pot),
    ]
    if not advice.in_range:
        out.append(text["out_of_range"])
    best = advice.best
    mixed = advice.in_range and advice.frequencies[best] < 0.85
    out += [text["mixed" if mixed else "recommend"].format(action=names[best]), text["table_head"]]
    for i, name in enumerate(names):
        own = f"{100 * advice.frequencies[i]:.0f}%" if advice.in_range else "-"
        out.append(
            f"  {own:>5}{100 * advice.range_frequencies[i]:>9.0f}%"
            f"{advice.evs[i] / CHIPS:>+11.2f}{advice.loss(i) / CHIPS:>10.2f}   {name}"
        )
    out += ["- " + reason for reason in reasons(advice, analyzer.street, text)]
    kind = "facing" if advice.to_call else "ip" if hero else "oop"
    out.append(text["leak"].format(tip=text[f"tip_{analyzer.street}_{kind}"]))
    return out


def reasons(advice: pa.PostflopAdvice, street: str, text: Text) -> list[str]:
    out = []
    best = advice.best
    label = advice.actions[best].label
    if advice.to_call:
        odds = advice.to_call / (advice.pot + advice.to_call)
        out.append(text["reason_odds"].format(
            call=bb(advice.to_call), odds=100 * odds, equity=100 * advice.equity
        ))
        if advice.state.raises == 1:  # a raise risks more than the amount to call
            fold = next(i for i, a in enumerate(advice.actions) if a.label == "f")
            out.append(text["reason_mdf"].format(
                mdf=100 * (1 - advice.to_call / advice.pot),
                defend=100 * (1 - advice.range_frequencies[fold]),
            ))
        if street == "turn":
            if label == "c" and advice.equity < odds:
                out.append(text["reason_implied"])
            elif label == "f" and advice.equity > odds:
                out.append(text["reason_unrealized"])
        elif label == "c" and advice.equity < 0.5:
            out.append(text["reason_catch"])
    else:
        out.append(text["reason_equity"].format(equity=100 * advice.equity))
    if label in "br":
        called, folds = advice.equity_when_called[best], advice.fold_to_bet[best]
        risk = advice.risk(best)
        if math.isnan(called) or called < 0.5:
            out.append(text["reason_bluff_" + street].format(
                need=100 * risk / (risk + advice.pot), folds=100 * folds,
                called=0 if math.isnan(called) else 100 * called,
            ))
        else:
            out.append(text["reason_value"].format(called=100 * called, folds=100 * folds))
    elif label == "c" and not advice.to_call:
        bets = [i for i, a in enumerate(advice.actions) if a.label == "b"]
        if bets:
            top = max(bets, key=lambda i: advice.evs[i])
            called = advice.equity_when_called[top]
            if advice.evs[best] - advice.evs[top] >= CLOSE * advice.pot and called < 0.5:
                out.append(text["reason_check_" + street].format(called=100 * called))
    ranked = np.sort(advice.evs)[::-1]
    if ranked[0] - ranked[1] < CLOSE * advice.pot:
        out.append(text["reason_close"].format(gap=(ranked[0] - ranked[1]) / CHIPS))
    return out


def sizes(text: str) -> list[float]:
    values = [float(x) for x in text.split(",") if x.strip()]
    if not values or not all(0 < v < 100 for v in values):
        raise argparse.ArgumentTypeError("sizes are positive pot fractions, e.g. 0.33,0.75")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help='Four or five cards, e.g. "Ks Th 7s 4d"')
    parser.add_argument("--hero", required=True, choices=("oop", "ip"))
    parser.add_argument("--hand", required=True, help="AsKd")
    parser.add_argument("--pot", required=True, type=float, help="Pot at the start of the street, in bb")
    parser.add_argument("--stack", required=True, type=float, help="Effective stack left, in bb")
    parser.add_argument("--actions", default="", help='Line so far: "x b6 r20" (raise to 20bb)')
    parser.add_argument(
        "--turn-actions",
        help='River only: turn line such as "x b6 c". --pot and --stack then refer to the turn',
    )
    parser.add_argument("--oop-range", help='"TT+,A2s+,KQo:0.5,AsKd", or @file')
    parser.add_argument("--ip-range")
    parser.add_argument("--preflop", help='Start from preflop ranges, e.g. "BTN:r BB:c"')
    parser.add_argument("--bet-sizes", type=sizes, help="Pot fractions, default 0.33,0.75,1.5")
    parser.add_argument("--raise-sizes", type=sizes, default=[1.0])
    parser.add_argument(
        "--accuracy", type=float, help="Percent of pot; default 0.5 on the turn, 0.3 on the river"
    )
    parser.add_argument("--solver", type=Path, default=ROOT / "cpp/build/river_solver_optimized")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/preflop_6max_100bb.json")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--iterations", type=int, default=300, help="Preflop iterations")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    args = parser.parse_args(argv)
    path = Path(__file__).parent / "locales" / f"postflop_{args.lang}.json"
    text: Text = json.loads(path.read_text(encoding="ascii"))

    try:
        cards = args.board.replace(" ", "").replace(",", "")
        board = [cards[i].upper() + cards[i + 1].lower() for i in range(0, len(cards) - 1, 2)]
        hand = args.hand[:1].upper() + args.hand[1:2].lower()
        hand += args.hand[2:3].upper() + args.hand[3:].lower()
        hand = "".join(card_str(c) for c in parse_hand(hand))
        if len(cards) not in (8, 10) or len({*board, hand[:2], hand[2:]}) != len(board) + 2:
            raise ValueError("Need four or five board cards and a hand, all different")
        street = "turn" if len(board) == 4 else "river"
        if street == "turn" and args.turn_actions:
            raise ValueError("--turn-actions needs five board cards; use --actions on the turn")
        pot, stack = round(args.pot * CHIPS), round(args.stack * CHIPS)
        if pot <= 0 or stack <= 0 or not 0.05 <= (args.accuracy or 1) <= 10:
            raise ValueError("--pot and --stack must be positive, --accuracy 0.05 to 10")
        ranges = load_ranges(args)
        notes = [text["note_preflop"]] if args.preflop else []
        if args.turn_actions:
            ranges, pot, stack = narrow_by_turn(
                ranges, board[:4], pot, stack, args.turn_actions, args
            )
            notes.append(text["note_narrowed"])
        line = parse_line(args.actions, pot, stack)
        hero = int(args.hero == "ip")
        if len(line.tokens) % 2 != hero:
            raise ValueError("It is not hero's turn after these actions (OOP acts first)")
        if not ranges[hero].get(hand):
            ranges[hero][hand] = HERO_WEIGHT
            notes.append(text["note_added"])
        config = build_config(
            board, pot, stack, ranges, line, args.bet_sizes or BETS[street], args.raise_sizes
        )
        analyzer = solve(config, args.solver, args.accuracy or ACCURACY[street])
        advice = pa.advise(analyzer, hand, line.tokens)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    print("\n".join(notes + format_advice(advice, line, analyzer, hand, text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
