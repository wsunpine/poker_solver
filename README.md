# River Poker Solver

This repository builds a no-limit Texas hold'em river subgame solver, starting with Kuhn and Leduc poker for validation. Core algorithms include CFR, CFR+, external-sampling MCCFR, Fictitious Play, and DCFR. Python is the reference implementation; C++ targets performance.

## Repository Layout

- `python/` reference implementation (algorithms, games, CLI tooling).
- `cpp/` optimized C++ flop, turn and river solver.

Contributor guide: see `AGENTS.md`.

## Quick Start

Python (Kuhn/Leduc):

```sh
PYTHONPATH=python/src python -m cli.run_exploitability --game kuhn --algo cfr
```

Python (river defaults):

```sh
PYTHONPATH=python/src python -m cli.run_river_exploitability --algo cfr+
```

Optimized C++ (river defaults):

```sh
cmake -S cpp -B cpp/build
cmake --build cpp/build -j
./cpp/build/river_solver_optimized --algo cfr+ --iters 2000
```

## Six-Max Preflop Coach

Solves a 100bb six-max cash preflop game with rake and turns the solution into hints.
The first command builds the equity table and solves (about a minute on 4 cores);
later commands reuse the results in `artifacts/`. Needs `numpy`.

```sh
python python/src/cli/preflop_coach.py solve
python python/src/cli/preflop_coach.py advise --hero BB --hand AQo --actions "UTG:r2.5"
python python/src/cli/preflop_coach.py chart --hero BTN
python python/src/cli/preflop_coach.py review configs/preflop_review_example.csv
```

- Hints are in Chinese by default; put `--lang en` before the command for English.
- `--actions` lists raises and calls before hero acts (`f`, `c`, `r`, optional size).
  Players who are not listed have folded.
- `review` groups the EV lost in your own decisions by type of leak.
- Stack, sizes and rake live in `configs/preflop_6max_100bb.json`; pass `--config` for others.

What the model does and does not cover:

- DCFR over 169 hand classes. The solver reports each player's best-response gain, which
  measures convergence inside this abstraction only.
- Flops are not solved. Pots that see a flop are valued as equity adjusted for position,
  initiative, playability and stack-to-pot ratio. Those weights (`RealizationModel`) are
  hand-tuned for 100bb, so close decisions and other stack depths are approximate.
- No limps, no cold calls of 3-bets, one size per raise level, 5-bets are all-in, and at
  most three players see a flop.
- Intended for study away from the table; most sites ban real-time assistance.

## Heads-Up Postflop Coach

Solves one flop, turn or river spot, together with every later street, and explains the
best play. Build the C++ solver first (see Quick Start).

```sh
# Flop decision with ranges from the preflop solution
python python/src/cli/postflop_coach.py --preflop "BTN:r BB:c" --pot 5.5 --stack 97.5 \
  --board "Ks 7h 2h" --hero ip --hand AcQc --actions "x"

# River decision; the flop and turn are solved first and their action narrows both ranges
python python/src/cli/postflop_coach.py --preflop "BTN:r BB:c" --pot 5.5 --stack 97.5 \
  --board "Ks 7h 2h 9c 4d" --flop-actions "x b1.82 c" --turn-actions "x b6.9 c" \
  --hero oop --hand Kd8d --actions "x b17"

# Your own ranges
python python/src/cli/postflop_coach.py --board "Ks Th 7s 4d" --pot 10 --stack 60 \
  --hero oop --hand 9s8s --actions "x b7.5" \
  --oop-range "22+,A2s+,K8s+,QTs+,98s,ATo+,KTo+" --ip-range "22+,A2s+,K5s+,Q9s+,A8o+,KTo+"
```

- Amounts are in big blinds. Actions: `x` check, `b15` bet 15, `r40` raise to 40, `c` call.
  Sizes in the line are added to that street's betting tree exactly.
- With `--flop-actions` or `--turn-actions`, `--pot` and `--stack` are the amounts at the
  start of the earliest street given.
- Ranges accept `TT+`, `A2s+`, `KQo:0.5`, `AsKd`, or `@file`.
- On 4 cores rivers take about a second, turns a few seconds, and flops about half a minute
  to two minutes depending on ranges. Flop solves are cached in `artifacts/postflop/`.
  Ranges that treat suits alike are faster on flops with equivalent suits.
- Default accuracy is 1% of the pot on flops, 0.5% on turns and 0.3% on rivers.
- Flop trees are small: 33% and 75% bets on the flop, 75% on later streets, one pot-sized
  raise per street, and all-in only when it is at most 1.5 pots. Turn and river solves
  offer more sizes.
- River exploitability is recomputed in Python on every run. Flop and turn exploitability
  is reported by the C++ solver; the tests check it against `algorithms/postflop_cfr.py`.
- No rake, two players only, and equal stacks.

Tests: `python -m pytest python/tests`.

## Subgame JSON Format

GUI exports a JSON file that both C++ solvers can load with `--config`. Key fields:

```json
{
  "board": ["Ks", "Th", "7s", "4d", "2s"],
  "pot": 1000,
  "stack": 9500,
  "bet_sizes": [1.0],
  "include_all_in": true,
  "max_raises": 1000,
  "players": [
    {"hands": ["AsKd", "..."], "weights": [1.0, "..."]},
    {"hands": ["AsKd", "..."], "weights": [1.0, "..."]}
  ]
}
```

Advanced sizing arrays (`oop_first_bets`, `ip_first_bets`, `oop_first_raises`, `ip_first_raises`, `oop_next_raises`,
`ip_next_raises`) are optional and default to `bet_sizes` when omitted.

## Notes

- Defaults use a uniform range, board `Ks Th 7s 4d 2s`, pot 1000, stacks 9500, and bet sizes `0.5, 1.0` with all-in enabled.
- For subgames saved from the GUI, pass `--config path/to/subgame.json`.
