# Optimized C++ Solver

This directory contains a stripped-down, performance-focused river solver. It targets CFR+, Linear CFR, and DCFR with alternating updates, a compact public tree, and vector-form showdown evaluation.

## Build

```sh
cmake -S cpp -B cpp/build
cmake --build cpp/build -j
```

To build with double-precision regrets/strategy sums, add `-DCFR_USE_DOUBLE=ON`:

```sh
cmake -S cpp -B cpp/build -DCFR_USE_DOUBLE=ON
cmake --build cpp/build -j
```

## Run

```sh
./cpp/build/river_solver_optimized --algo cfr+ --iters 2000
```
To load a subgame JSON file produced by the GUI, pass `--config path/to/subgame.json`.

## Flop and Turn Subgames

A config with three or four board cards solves that street and all later ones with DCFR on
all cores. Optional fields: `turn_bet_sizes`, `turn_raise_sizes`, `turn_max_raises`, the same
for `river_`, and `all_in_spr` (offer all-in only up to that many pots).

```sh
./cpp/build/river_solver_optimized --config flop.json --iters 1000 --target-exp 10 --dump-strategy out.json
```

- `--target-exp` is in chips and `--threads N` limits the cores.
- `--max-memory-gb X` (default 10) refuses larger games before allocating them.
- Later streets are stored in 16 bits. Cards that differ only by a suit swap are merged when
  both ranges allow it; `--no-isomorphism` turns this off.
- `--dump-later` also writes later streets (very large; meant for checking small games).
