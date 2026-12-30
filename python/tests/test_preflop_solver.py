import numpy as np
import pytest
from algorithms.preflop_cfr import PreflopSolver, RealizationModel
from algorithms.preflop_equity import class_combo_counts
from games.preflop_holdem import CALL, CLASS_INDEX, FOLD, RAISE, PreflopConfig

WEIGHTS = class_combo_counts() / 1326
RAW_EQUITY = RealizationModel(0, 0, 0, 0, 0, 0)


def scripted(solver, moves):
    """Everyone folds except the given (history-of-nonfolds -> action) entries."""
    strategy = np.zeros_like(solver.regrets)
    for row, index in enumerate(solver.decisions):
        node = solver.nodes[index]
        active = tuple((p, a) for p, a in node.history if a != FOLD)
        strategy[row, moves.get((node.actor, active), FOLD)] = 1
    return strategy


def root_values(solver, strategy):
    terminal = solver._terminal_values(*solver._forward(strategy))
    return solver._backward(strategy, terminal)[0]


def test_terminal_payoffs_match_hand_calculation(tables):
    solver = PreflopSolver(PreflopConfig(rake=0.0), tables, RAW_EQUITY)
    walk = solver.player_values(scripted(solver, {}))
    np.testing.assert_allclose(walk, [0, 0, 0, 0, -0.5, 0.5], atol=1e-4)

    # Button opens any two, big blind calls any two: pot 5.5.
    opened = ((3, RAISE),)
    values = root_values(solver, scripted(solver, {(3, ()): RAISE, (5, opened): CALL}))
    equity = (tables.combos * tables.heads_up).sum(axis=1)
    np.testing.assert_allclose(values[3], 5.5 * equity - 2.5, atol=1e-3)
    np.testing.assert_allclose(values[5], 5.5 * equity - 2.5, atol=1e-3)
    assert values[4] == pytest.approx(-0.5, abs=1e-4)

    # Small blind calls too: three-way pot of 7.5.
    both = opened + ((4, CALL),)
    moves = {(3, ()): RAISE, (4, opened): CALL, (5, both): CALL}
    values = root_values(solver, scripted(solver, moves))
    ace = CLASS_INDEX["AA"]
    assert values[3, ace] == pytest.approx(7.5 * 0.734 - 2.5, abs=0.12)
    # Ignoring removal between the two opponents overpays about 1% of the pot.
    assert (values @ WEIGHTS).sum() == pytest.approx(0, abs=0.02 * 7.5)


def test_rake_is_taken_only_after_a_flop(tables):
    solver = PreflopSolver(PreflopConfig(), tables, RAW_EQUITY)
    opened = {(3, ()): RAISE}
    assert solver.player_values(scripted(solver, opened)).sum() == pytest.approx(0, abs=1e-3)
    called = {**opened, (5, ((3, RAISE),)): CALL}
    total = solver.player_values(scripted(solver, called)).sum()
    assert total == pytest.approx(-0.05 * 5.5, abs=2e-3)


def test_all_in_has_no_realization_adjustment():
    assert RealizationModel().depth_weight(0) == 0


def test_converges(solver):
    # Regression threshold in big blinds per hand, per player.
    gains = solver.best_response_gains(solver.average_strategy())
    assert gains.min() > -1e-3
    assert gains.max() < 0.04


def test_strategies_are_legal_distributions(solver):
    strategy = solver.average_strategy()
    np.testing.assert_allclose(strategy.sum(axis=1), 1, atol=1e-4)
    assert np.abs(strategy[~solver.legal]).max() == 0


def test_equilibrium_shape(solution):
    from algorithms.preflop_advice import locate

    opens = [solution.range_frequencies(locate(solution, p, "").index)[RAISE]
             for p in ("UTG", "HJ", "CO", "BTN")]
    assert opens == sorted(opens)
    assert 0.10 < opens[0] < 0.22 and 0.35 < opens[3] < 0.55
    # Better price: the big blind continues more than the small blind.
    folds = [solution.range_frequencies(locate(solution, p, "BTN:r").index)[FOLD]
             for p in ("SB", "BB")]
    assert folds[0] > folds[1]
