from pathlib import Path

import numpy as np
import pytest
from algorithms.postflop_advice import RiverAnalyzer, advise, class_range, parse_range
from algorithms.preflop_advice import LineError, flop_ranges
from algorithms.vector_cfr import VectorCFRConfig, VectorCFRTrainer
from cli import postflop_coach
from cli.postflop_coach import Line, build_config, build_game, parse_line, solve
from games.preflop_holdem import HAND_CLASSES

SOLVER = Path(__file__).resolve().parents[2] / "cpp/build/river_solver_optimized"
needs_cpp = pytest.mark.skipif(not SOLVER.exists(), reason="C++ solver is not built")
BOARD = ["Ah", "Kd", "8c", "5s", "2d"]


def polar_config():
    """In position holds the nuts or air, out of position only bluff-catchers."""
    ranges = [parse_range("K9s"), parse_range("AA,JTs")]
    config = build_config(BOARD, 1000, 1000, ranges, Line(), [1.0], [1.0])
    config["include_all_in"] = False
    return config


def python_solve(config, iterations):
    game = build_game(config)
    trainer = VectorCFRTrainer(game, VectorCFRConfig(use_dcfr=True))
    trainer.run(iterations)
    return RiverAnalyzer(game, trainer.average_strategy_profile())


def check_polar(analyzer):
    assert analyzer.exploitability() < 5
    # Pot-sized bet: bluff one combo per two value combos; call half the time.
    nuts = advise(analyzer, "AsAc", ["c"])
    air = advise(analyzer, "JsTs", ["c"])
    catcher = advise(analyzer, "Ks9s", ["c", "b1000"])
    assert nuts.frequencies[1] > 0.99
    assert air.frequencies[1] == pytest.approx(3 / 2 / 4, abs=0.03)
    assert catcher.range_frequencies[0] == pytest.approx(0.5, abs=0.03)
    assert catcher.equity == pytest.approx(1 / 3, abs=0.03)
    assert catcher.evs[1] == 0
    assert nuts.evs[1] == pytest.approx(1500, abs=40)
    assert nuts.equity_when_called[1] == 1 and air.equity_when_called[1] == 0


def test_python_solver_matches_closed_form():
    check_polar(python_solve(polar_config(), 1000))


@needs_cpp
def test_cpp_solver_matches_closed_form():
    check_polar(solve(polar_config(), SOLVER, 0.1))


@needs_cpp
def test_cpp_uses_per_seat_sizes():
    """The C++ tree must match the Python reference when every size list differs."""
    ranges = [parse_range("KQs,K9s,QJs,88"), parse_range("AKs,A5s,JTs,55")]
    config = build_config(BOARD, 1000, 6000, ranges, Line(), [1.0], [1.0])
    config.update(oop_first_bets=[0.3], ip_first_bets=[0.6], oop_first_raises=[0.7],
                  ip_first_raises=[0.8], oop_next_raises=[0.9], ip_next_raises=[1.1])
    cpp = solve(config, SOLVER, 0.1)
    reference = python_solve(config, 300)
    for player in (0, 1):
        assert cpp.profile[player].keys() == reference.profile[player].keys()
    # Raises on a mismatch between strategy actions and tree actions.
    assert cpp.exploitability() <= 1.0 + 1e-3
    assert reference.exploitability() < 1

    def value(analyzer):
        root = analyzer.game.initial_state()
        return analyzer.weights[0] @ analyzer.best_response(0, root, analyzer.weights[1])

    # Best responses to near-equilibria are within their combined exploitability.
    assert value(cpp) == pytest.approx(value(reference), abs=4)


def test_parse_range():
    assert len(parse_range("AA")) == 6
    assert len(parse_range("QQ+")) == 18
    assert len(parse_range("ATs+")) == 16
    assert len(parse_range("A2s+")) == 48
    assert len(parse_range("AK")) == 16
    assert len(parse_range("random")) == 1326
    weighted = parse_range("AKo:0.5, AsKd:0.1")
    assert len(weighted) == 12
    assert sorted(set(weighted.values())) == [0.1, 0.5]
    for bad in ("", "AAs", "AXs", "A", "AK:-1", "AK:nan", "AA:0", "AsAs"):
        with pytest.raises(ValueError):
            parse_range(bad)


def test_parse_line():
    line = parse_line("x b6.6 r25", 2000, 6000)
    assert line.tokens == ["c", "b660", "r1840"]
    assert line.first_bets == [[], [0.33]]
    assert line.first_raises[0][0] == pytest.approx(1840 / 3320)
    for bad in ("b70", "c", "x x x", "b6 x", "b6 r6", "r6", "b6 b12", "b6 c x", "z", "b"):
        with pytest.raises(ValueError):
            parse_line(bad, 2000, 6000)


def test_ranges_from_preflop(solution):
    (oop, oop_weights), (ip, ip_weights) = flop_ranges(solution, "BTN:r BB:c")
    assert (oop, ip) == ("BB", "BTN")
    button = class_range(HAND_CLASSES, ip_weights)
    assert button["AcAs"] > 0.9
    assert oop_weights[HAND_CLASSES.index("72o")] < 0.05
    assert np.all((ip_weights >= 0) & (ip_weights <= 1 + 1e-6))
    for actions in ("BTN:r", "CO:r BTN:c BB:c"):
        with pytest.raises(LineError):
            flop_ranges(solution, actions)


@needs_cpp
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_cli(capsys, lang):
    base = ["--board", "Ks Th 7s 4d 2s", "--pot", "20", "--stack", "60", "--lang", lang,
            "--oop-range", "77+,ATs+,KTs+,QJs", "--ip-range", "77+,ATs+,KTs+,QJs,98s"]
    for hero, hand, actions in [
        ("oop", "QdJd", ""), ("ip", "AsQs", "x"), ("ip", "9h8h", "x"), ("oop", "KcJc", "x b17"),
        ("ip", "QdJd", "x b6 r25"), ("oop", "3c3d", "x b60"),
    ]:
        command = ["--hero", hero, "--hand", hand, "--actions", actions]
        assert postflop_coach.main(base + command) == 0
        out = capsys.readouterr().out
        assert "{" not in out and "nan" not in out
    for hero, hand, actions in [("ip", "AsQs", ""), ("oop", "KsQd", ""), ("oop", "AcAd", "x x")]:
        assert postflop_coach.main(base + ["--hero", hero, "--hand", hand, "--actions", actions]) == 2


def test_locales_match():
    import json

    folder = Path(postflop_coach.__file__).parent / "locales"
    zh, en = (json.loads((folder / f"postflop_{x}.json").read_text("ascii")) for x in ("zh", "en"))
    assert zh.keys() == en.keys()
