import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from algorithms.postflop_advice import EarlyStreetAnalyzer, advise, parse_range, same_class
from algorithms.postflop_cfr import PostflopReference, first_street
from cli import postflop_coach
from cli.postflop_coach import Line, build_config, parse_line, solve

SOLVER = Path(__file__).resolve().parents[2] / "cpp/build/river_solver_optimized"
needs_cpp = pytest.mark.skipif(not SOLVER.exists(), reason="C++ solver is not built")
BOARD = ["Ks", "Th", "7s", "4d"]


def flop_config(board, oop, ip, stack=3000, raises=1):
    """One small size per street, so that the dense reference stays fast."""
    config = build_config(
        board, 1000, stack, [parse_range(oop), parse_range(ip)], Line(), [0.7], [1.0])
    config.update(max_raises=raises, turn_max_raises=raises, river_max_raises=raises,
                  turn_bet_sizes=[0.6], river_bet_sizes=[0.8], all_in_spr=0.9)
    return config


def small_config(stack=4000):
    """Overlapping ranges, ties, draws and uneven weights."""
    ranges = [parse_range("AKs,KQs,99,T9s,65s,AdQd:0.4"), parse_range("KTs,77,AJs,86s,KdQd:0.7")]
    config = build_config(BOARD, 1000, stack, ranges, Line(), [0.7], [1.0])
    config.update(river_bet_sizes=[0.6])
    return config


def run_cpp(config, folder, *extra):
    source, target = folder / "game.json", folder / "out.json"
    source.write_text(json.dumps(config))
    run = subprocess.run(
        [str(SOLVER), "--config", str(source), "--dump-strategy", str(target), *extra],
        capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stderr
    reported = float(run.stdout.rsplit("exploitability_chips=", 1)[1].split()[0])
    return reported, json.loads(target.read_text())["players"]


@needs_cpp
@pytest.mark.parametrize("stack, iterations", [(4000, 5), (4000, 150), (500, 40)])
def test_cpp_exploitability_matches_reference(tmp_path, stack, iterations):
    config = small_config(stack)
    reported, players = run_cpp(config, tmp_path, "--iters", str(iterations), "--dump-later")
    reference = PostflopReference(config)
    reference.load_dump(players)
    assert reference.exploitability() == pytest.approx(reported, abs=0.02)


@needs_cpp
@pytest.mark.parametrize("stack, iterations", [(3000, 30), (700, 10)])
def test_flop_exploitability_matches_reference(tmp_path, stack, iterations):
    """Covers three streets, and flop all-ins with the short stack."""
    config = flop_config(["Ks", "Ts", "7h"], "AsKh,QsJs,9s8h:0.3,7c7d",
                         "KdTd,AhQh:0.5,6s5s,9s8h", stack)
    reported, players = run_cpp(config, tmp_path, "--iters", str(iterations), "--dump-later")
    reference = PostflopReference(config)
    reference.load_dump(players)
    assert reference.exploitability() == pytest.approx(reported, abs=0.05)


@needs_cpp
@pytest.mark.parametrize("board, cards", [
    (["Ks", "Ts", "7h"], 36), (["Ks", "Ts", "7s"], 23), (["Ks", "Kh", "7d"], 37),
    (["Ks", "Td", "7h"], 49),
])
def test_isomorphism_does_not_change_the_game(tmp_path, board, cards):
    config = flop_config(board, "AA,KQ,QJ,98", "KT,AQ,65", raises=2)
    # After a few iterations rounding has not yet pushed the two runs apart.
    merged = run_cpp(config, tmp_path, "--iters", "3")
    plain = run_cpp(config, tmp_path, "--iters", "3", "--no-isomorphism")
    assert merged[0] == pytest.approx(plain[0], rel=2e-3)
    for a, b in zip(merged[1], plain[1]):
        for key, node in a["profile"].items():
            np.testing.assert_allclose(node["evs"], b["profile"][key]["evs"], atol=3)
    source = tmp_path / "game.json"
    out = subprocess.run([str(SOLVER), "--config", str(source), "--iters", "1"],
                         capture_output=True, text=True, check=True).stdout
    assert f"next_cards={cards} " in out


@needs_cpp
def test_uneven_suits_switch_isomorphism_off(tmp_path):
    config = flop_config(["Ks", "Ts", "7h"], "AcKc,QQ", "AK,99")
    source = tmp_path / "game.json"
    source.write_text(json.dumps(config))
    out = subprocess.run([str(SOLVER), "--config", str(source), "--iters", "1"],
                         capture_output=True, text=True, check=True).stdout
    assert "next_cards=49 " in out


@needs_cpp
def test_memory_limit(tmp_path):
    source = tmp_path / "game.json"
    source.write_text(json.dumps(flop_config(["Ks", "Ts", "7h"], "random", "random")))
    run = subprocess.run([str(SOLVER), "--config", str(source), "--max-memory-gb", "0.01"],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 1 and "GB" in run.stderr


@needs_cpp
def test_flop_cache(tmp_path, monkeypatch):
    config = flop_config(["Ks", "Ts", "7h"], "AK,77", "KT,AQ")
    first = solve(config, SOLVER, 20, tmp_path)
    monkeypatch.setattr(postflop_coach, "run_solver", lambda *_: pytest.fail("not cached"))
    second = solve(config, SOLVER, 20, tmp_path)
    assert first.exploitability() == second.exploitability()
    assert len(list(tmp_path.iterdir())) == 1


def test_same_class():
    assert len(same_class("AsKs")) == 4
    assert len(same_class("AsKd")) == 12
    assert len(same_class("7c7d")) == 6


def test_all_in_limit():
    config = flop_config(["Ks", "Ts", "7h"], "AA", "KQ", stack=3000)
    assert [a.amount for a in first_street(config).legal_actions(
        first_street(config).initial_state())] == [0, 700]
    config["stack"] = 900
    assert [a.amount for a in first_street(config).legal_actions(
        first_street(config).initial_state())] == [0, 700, 900]


@needs_cpp
def test_solvers_agree(tmp_path):
    config = small_config()
    reported, players = run_cpp(config, tmp_path, "--iters", "150", "--dump-later")
    cpp = PostflopReference(config)
    cpp.load_dump(players)
    python = PostflopReference(config)
    python.run(150)
    assert python.exploitability() < 12 and reported < 12
    # Best responses to two near-equilibria differ by at most their summed gaps.
    gap = 2 * (python.exploitability() + reported)
    for a, b in zip(python.best_response_values(), cpp.best_response_values()):
        assert a == pytest.approx(b, abs=gap)


@needs_cpp
def test_thread_count_does_not_change_the_result(tmp_path):
    results = [run_cpp(small_config(), tmp_path, "--iters", "20", "--threads", n) for n in "14"]
    assert results[0] == results[1]


@needs_cpp
def test_reported_evs_match_best_response(tmp_path):
    """Root EVs, maximized per hand, must add up to the best-response value."""
    config = small_config()
    _, players = run_cpp(config, tmp_path, "--iters", "60", "--dump-later")
    reference = PostflopReference(config)
    reference.load_dump(players)
    best = np.array(players[0]["profile"]["root"]["evs"]).max(axis=1)
    deals = reference.weights[0] * (reference.root.compatible[0] @ reference.weights[1])
    expected = reference.best_response_values()[0]
    assert best @ deals / deals.sum() == pytest.approx(expected, abs=0.05)
    for player in players:
        for node in player["profile"].values():
            if "f" in node["actions"]:
                folded = np.array(node["evs"])[:, node["actions"].index("f")]
                assert np.abs(folded).max() < 0.01


def test_turn_equity():
    config = build_config(["Kc", "7d", "4h", "2s"], 100, 100, [
        parse_range("KsAs,2c2h"), parse_range("KhKd,AcQc")], Line(), [1.0], [1.0])
    analyzer = EarlyStreetAnalyzer(first_street(config), {}, {}, 0.0)
    names = [[set(h.cards) for h in side] for side in analyzer.game.hands]
    sets = next(i for i, c in enumerate(names[0]) if all(x % 13 == 0 for x in c))
    kings = next(i for i, c in enumerate(names[1]) if all(x % 13 == 11 for x in c))
    assert analyzer.equity_row(1, kings)[sets] == pytest.approx(43 / 44)
    # A set of twos beats a set of kings only with the last two: 1 of 44 rivers.
    assert analyzer.equity_row(0, sets)[kings] == pytest.approx(1 / 44)


def test_closed_line():
    line = parse_line("x b7.5 c", 1000, 6000, closed=True)
    assert line.tokens == ["c", "b750", "c"] and line.paid == [750, 750]
    assert parse_line("x x", 1000, 6000, closed=True).paid == [0, 0]
    for bad in ("x", "b5", "x x x", "b5 c x", ""):
        with pytest.raises(ValueError):
            parse_line(bad, 1000, 6000, closed=True)


@needs_cpp
def test_obvious_turn_advice():
    config = build_config(
        BOARD, 1000, 4000, [parse_range("KcKd,9s8s,3c2c,AhTd"), parse_range("AKo,QQ,JTs,65s")],
        parse_line("x b7.5", 1000, 4000), [0.75], [1.0],
    )
    analyzer = solve(config, SOLVER, 0.5)
    assert analyzer.exploitability() <= 5
    nuts = advise(analyzer, "KcKd", ["c", "b750"])
    air = advise(analyzer, "3c2c", ["c", "b750"])
    assert nuts.equity > 0.9 and nuts.evs[nuts.best] > 1750
    assert nuts.actions[nuts.best].label in "cr"
    assert air.evs.max() < 100


@needs_cpp
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_cli(capsys, lang):
    base = ["--pot", "10", "--stack", "40", "--lang", lang, "--accuracy", "2",
            "--oop-range", "77+,ATs+,KTs+,QJs,98s", "--ip-range", "77+,ATs+,KTs+,QJs,98s"]

    def run(*arguments):
        code = postflop_coach.main([*base, *arguments])
        return code, capsys.readouterr().out

    turn, river = ["--board", "KsTh7s4d"], ["--board", "KsTh7s4d2c"]
    for arguments in (
        [*turn, "--hero", "oop", "--hand", "9s8s"],
        [*turn, "--hero", "oop", "--hand", "9s8s", "--actions", "x b6.5"],
        [*turn, "--hero", "ip", "--hand", "QdJd", "--actions", "b6.5"],
        [*river, "--hero", "oop", "--hand", "KcJc", "--turn-actions", "x b6.5 c"],
        [*river, "--hero", "ip", "--hand", "3c3d", "--turn-actions", "x x", "--actions", "x"],
    ):
        code, out = run(*arguments)
        assert code == 0
        assert "{" not in out and "nan" not in out
    for arguments in (
        [*turn, "--hero", "oop", "--hand", "9s8s", "--turn-actions", "x x"],
        [*river, "--hero", "oop", "--hand", "KcJc", "--turn-actions", "x b6.5"],
        [*river, "--hero", "oop", "--hand", "KcJc", "--turn-actions", "b40 c"],
        ["--board", "KsTh", "--hero", "oop", "--hand", "KcJc"],
    ):
        assert run(*arguments)[0] == 2


@needs_cpp
def test_cli_through_all_streets(tmp_path, capsys):
    base = ["--pot", "10", "--stack", "30", "--artifacts", str(tmp_path), "--hero", "oop",
            "--hand", "AcKc", "--oop-range", "AK,QJs,77", "--ip-range", "KQ,KT,AQs,99"]
    for arguments in (
        ["--board", "KsTs7h", "--accuracy", "5", "--actions", "x b3.3"],
        ["--board", "KsTs7h2c", "--flop-actions", "x b3.3 c"],
        ["--board", "KsTs7h2c3d", "--flop-actions", "x b3.3 c", "--turn-actions", "x x"],
    ):
        assert postflop_coach.main([*base, *arguments]) == 0
        out = capsys.readouterr().out
        assert "{" not in out and "nan" not in out
    for arguments in (
        ["--board", "KsTs7h", "--flop-actions", "x x"],
        ["--board", "KsTs7h2c3d", "--flop-actions", "x x"],
    ):
        assert postflop_coach.main([*base, *arguments]) == 2


@needs_cpp
def test_turn_action_narrows_the_river_range():
    ranges = [parse_range("AK,99,QJs,3c2c"), parse_range("AK,KT,TT,55,A5s")]
    narrowed, pot, stack = postflop_coach.narrow(ranges, BOARD, 1000, 4000, "x b7.5 c", SOLVER)
    assert (pot, stack) == (2500, 3250)
    called = narrowed[0]
    king = max(w for h, w in called.items() if "A" in h and "K" in h)
    air = max((w for h, w in called.items() if {h[0], h[2]} == {"3", "2"}), default=0)
    # Top pair also raises, so its calling weight is below the maximum of one.
    assert king > 0.3 and air < 0.05


@needs_cpp
@pytest.mark.parametrize("board", [BOARD, [*BOARD, "2c"]])
def test_half_chip_sizes_match_the_cpp_tree(board):
    """75% of 550 is 412.5 chips; both sides must round it the same way."""
    ranges = [parse_range("AK,99"), parse_range("KT,55")]
    config = build_config(board, 550, 4000, ranges, Line(), [0.75], [1.0])
    analyzer = solve(config, SOLVER, 1.0)
    names = [f"{a.label}{a.amount}" for a in advise(analyzer, "AcKc", []).actions]
    assert "b413" in names
