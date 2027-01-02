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

## Turn Subgames

A config with four board cards solves the turn and all rivers with linear CFR on all cores.
The config may add `river_bet_sizes`, `river_raise_sizes` and `river_max_raises`.

```sh
./cpp/build/river_solver_optimized --config turn.json --iters 1000 --target-exp 5 --dump-strategy out.json
```

`--target-exp` is in chips, `--threads N` limits the cores, and `--dump-rivers` also writes
every river strategy (large; meant for checking small ranges).
