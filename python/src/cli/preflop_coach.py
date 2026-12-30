"""Six-max cash preflop coach: solve, advise, chart and review commands."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from algorithms import preflop_advice as pa
from algorithms.preflop_cfr import PreflopSolver, RealizationModel
from algorithms.preflop_equity import load_or_build
from games.preflop_holdem import (
    CALL,
    FOLD,
    HAND_CLASSES,
    POSITIONS,
    RAISE,
    PreflopConfig,
)

ROOT = Path(__file__).resolve().parents[3]
EQUITY_BOARDS, EQUITY_SEED = 40000, 7
Text = dict[str, str]


def load_text(lang: str) -> Text:
    path = Path(__file__).parent / "locales" / f"preflop_{lang}.json"
    return json.loads(path.read_text(encoding="ascii"))


def get_solution(args: argparse.Namespace, force: bool = False) -> pa.Solution:
    """Load the cached solution, solving first if it is missing or out of date."""
    cfg = PreflopConfig.load(args.config)
    artifacts = Path(args.artifacts)
    path = artifacts / f"{args.config.stem}.npz"
    tables = load_or_build(artifacts / "preflop_equity.npz", EQUITY_BOARDS, EQUITY_SEED)
    if path.exists() and not force:
        solution = pa.Solution.load(path, tables)
        if (solution.cfg, solution.meta["model"]) == (cfg, asdict(RealizationModel())):
            return solution
    log = lambda text: print(text, file=sys.stderr, flush=True)
    solver = PreflopSolver(cfg, tables)
    log(f"config={cfg.to_dict()} model={asdict(solver.model)}")
    log(f"equity_boards={EQUITY_BOARDS} seed={EQUITY_SEED} nodes={len(solver.nodes)}")
    while solver.iterations < args.iterations:
        solver.run(min(100, args.iterations - solver.iterations))
        gains = solver.best_response_gains(solver.average_strategy())
        log(f"iter {solver.iterations}: best-response gains (bb/hand) {np.round(gains, 4)}")
    solution = pa.Solution.from_solver(solver)
    solution.save(path)
    log(f"saved {path}")
    return solution


def action_name(text: Text, action: int, all_in: bool = False) -> str:
    if action == RAISE:
        return text["allin"] if all_in else text["raise_"]
    return text["fold"] if action == FOLD else text["call"]


def line_text(solution: pa.Solution, spot: pa.Spot, text: Text) -> str:
    """Describe the line with modeled sizes, e.g. ``CO raise 2.5``."""
    parts = []
    index = 0
    for player, action in solution.nodes[spot.index].history:
        index = solution.nodes[index].children[action]
        if action == RAISE:
            size = solution.nodes[index].invested[player]
            parts.append(f"{POSITIONS[player]} {text['raise_']} {size:g}")
        elif action == CALL:
            parts.append(f"{POSITIONS[player]} {text['call']}")
    return ", ".join(parts) or text["opening"]


def format_advice(solution: pa.Solution, advice: pa.Advice, text: Text) -> list[str]:
    node = solution.nodes[advice.spot.index]
    hand = HAND_CLASSES[advice.hand]
    out = [
        text["header"].format(
            hero=POSITIONS[node.actor], hand=hand, line=line_text(solution, advice.spot, text)
        )
    ]
    if not advice.in_range:
        out.append(text["out_of_range"])
    if advice.rare:
        out.append(text["rare"])
    for pos, actual, model in advice.spot.size_notes:
        out.append(text["size"].format(pos=pos, actual=f"{actual:g}", model=f"{model:g}"))

    label = action_name(text, advice.best, advice.raise_is_all_in)
    if advice.best == RAISE and not advice.raise_is_all_in:
        size = solution.nodes[node.children[RAISE]].invested[node.actor]
        label += f" {size:g}bb"
    pure = not advice.in_range or advice.frequencies[advice.best] >= 1 - pa.MIXED_FREQ
    out += [text["recommend" if pure else "mixed"].format(action=label), text["table_head"]]
    for action in advice.legal:
        name = action_name(text, action, advice.raise_is_all_in)
        freq = f"{advice.frequencies[action] * 100:.0f}%" if advice.in_range else "-"
        out.append(f"  {name:<8}{freq:>8}{advice.evs[action]:>+12.2f}{advice.loss(action):>13.2f}")

    evs = advice.evs
    ranked = sorted((float(evs[a]) for a in advice.legal), reverse=True)
    if advice.kind == "rfi":
        key = "reason_open" if advice.best == RAISE else "reason_open_fold"
        out.append("- " + text[key].format(
            ev=evs[RAISE], n=advice.players_behind, freq=advice.raise_frequency * 100
        ))
    else:
        out.append("- " + text["reason_odds"].format(
            odds=advice.pot_odds * 100, equity=advice.equity * 100,
            villain=POSITIONS[advice.villain],
        ))
        if CALL in advice.legal and evs[CALL] < 0 and advice.equity > advice.pot_odds:
            out.append("- " + text["reason_trap"])
        gap = evs[RAISE] - evs[CALL]
        if advice.best == RAISE and CALL in advice.legal and gap >= pa.MISTAKE_BB:
            out.append("- " + text["reason_raise"].format(gap=gap))
        if advice.best == RAISE and hand[0] in "AK":
            out.append("- " + text["reason_block"])
    if ranked[0] - ranked[1] < pa.MISTAKE_BB:
        out.append("- " + text["reason_close"].format(gap=ranked[0] - ranked[1]))
    out.append(text["leak"].format(tip=text["tip_" + advice.kind]))
    return out


def format_chart(solution: pa.Solution, spot: pa.Spot, text: Text) -> list[str]:
    freq = solution.range_frequencies(spot.index) * 100
    head = text["chart_head"].format(
        hero=POSITIONS[solution.nodes[spot.index].actor],
        line=line_text(solution, spot, text), fold=freq[0], call=freq[1], raise_=freq[2],
    )
    return [head, *pa.chart(solution, spot), text["chart_key"]]


def format_review(result: pa.Review, text: Text) -> list[str]:
    bad = sum(len(leak.losses) for leak in result.mistakes) + len(result.limps)
    out = [text["review_head"].format(
        n=result.decisions, bad=bad, loss=result.total_loss,
        per=100 * result.total_loss / max(1, result.decisions),
    )]
    tips = []
    for leak in result.mistakes:
        out.append(text["review_item"].format(
            spot=text["spot_" + leak.kind], best=action_name(text, leak.best),
            did=action_name(text, leak.did), n=len(leak.losses), loss=sum(leak.losses),
            examples=", ".join(leak.examples[:3]),
        ))
        tips.append(leak.kind)
    if result.limps:
        out.append(text["review_limp"].format(
            spot=text["spot_rfi"], n=len(result.limps), examples=", ".join(result.limps[:3])
        ))
        tips.append("rfi")
    if not bad:
        out.append(text["review_none"])
    out += ["  " + text["leak"].format(tip=text["tip_" + kind]) for kind in dict.fromkeys(tips)]
    for row, error in result.skipped:
        out.append(text["review_skip"].format(row=row, error=error_text(error, text)))
    return out


def error_text(error: Exception, text: Text) -> str:
    if isinstance(error, pa.LineError) and "err_" + error.key in text:
        return text["err_" + error.key].format(**error.details)
    return str(error)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/preflop_6max_100bb.json")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("solve", help="Solve and cache the configured game.")
    for name in ("advise", "chart"):
        sub = commands.add_parser(name)
        sub.add_argument("--hero", required=True, help="UTG, HJ, CO, BTN, SB or BB")
        sub.add_argument("--actions", default="", help='e.g. "CO:r2.5 BTN:c"; others fold')
        if name == "advise":
            sub.add_argument("--hand", required=True, help="AKs, AKo, TT or AsKd")
    sub = commands.add_parser("review", help="Find leaks in a CSV of your decisions.")
    sub.add_argument("csv", type=Path, help="Columns: hero,hand,actions,hero_action")
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    text = load_text(args.lang)
    solution = get_solution(args, force=args.command == "solve")
    try:
        if args.command == "advise":
            advice = pa.advise(solution, args.hero, args.hand, args.actions)
            lines = format_advice(solution, advice, text)
        elif args.command == "chart":
            lines = format_chart(solution, pa.locate(solution, args.hero, args.actions), text)
        elif args.command == "review":
            with args.csv.open(encoding="utf-8-sig", newline="") as handle:
                lines = format_review(pa.review(solution, csv.DictReader(handle)), text)
        else:
            lines = [json.dumps(solution.meta, indent=2)]
    except (ValueError, OSError) as error:
        print(error_text(error, text), file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
