import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def tables():
    from algorithms.preflop_equity import build_equity_tables

    return build_equity_tables(boards=8000, seed=3)


@pytest.fixture(scope="session")
def solver(tables):
    from algorithms.preflop_cfr import PreflopSolver
    from games.preflop_holdem import PreflopConfig

    result = PreflopSolver(PreflopConfig(), tables)
    result.run(100)
    return result


@pytest.fixture(scope="session")
def solution(solver):
    from algorithms.preflop_advice import Solution

    return Solution.from_solver(solver)
