import json
from dataclasses import asdict

import numpy as np
import pytest
from algorithms.preflop_advice import LineError, Solution, advise, locate, review
from algorithms.preflop_cfr import RealizationModel
from cli import preflop_coach
from games.preflop_holdem import CALL, FOLD, RAISE


def test_obvious_advice(solution):
    assert advise(solution, "UTG", "AA").best == RAISE
    assert advise(solution, "UTG", "72o").best == FOLD
    assert advise(solution, "BB", "AsAh", "BTN:r2.5").best == RAISE
    assert advise(solution, "BTN", "KK", "BTN:r BB:r BTN:r BB:r").best == CALL


def test_out_of_range_hand_uses_ev(solution):
    advice = advise(solution, "BB", "72o", "BTN:r BB:r BTN:r")
    assert not advice.in_range
    assert advice.best == FOLD


def test_pot_odds(solution):
    advice = advise(solution, "BB", "KQs", "BTN:r2.5")
    assert advice.pot_odds == pytest.approx(1.5 / 5.5)
    assert 0 < advice.equity < 1


def test_size_note(solution):
    assert locate(solution, "BB", "BTN:r2.5").size_notes == []
    assert locate(solution, "BB", "BTN:r5").size_notes == [("BTN", 5.0, 2.5)]


@pytest.mark.parametrize("hero, actions, key", [
    ("BB", "CO:c", "limp"),
    ("BB", "UTG:r HJ:r CO:c", "action"),
    ("BB", "BTN:r CO:r", "order"),
    ("CO", "BTN:r", "order"),
    ("BB", "BTN", "syntax"),
    ("BB", "BTN:rx", "syntax"),
    ("MP", "", "syntax"),
])
def test_bad_lines(solution, hero, actions, key):
    with pytest.raises(LineError) as error:
        advise(solution, hero, "AA", actions)
    assert error.value.key == key


def test_review(solution):
    def row(hero, hand, actions, did):
        return {"hero": hero, "hand": hand, "actions": actions, "hero_action": did}

    result = review(solution, [
        row("UTG", "72o", "", "r"), row("UTG", "J2o", "", "r"), row("UTG", "AA", "", "f"),
        row("CO", "JTs", "", "c"), row("BTN", "AA", "CO:r", "r"),
        row("BB", "AA", "CO:c", "r"), row("BB", "zz", "CO:r", "r"), row("BB", "AA", "CO:r", "x"),
    ])
    assert result.decisions == 5
    assert {(x.best, x.did): len(x.losses) for x in result.mistakes} == {
        (FOLD, RAISE): 2, (RAISE, FOLD): 1}
    assert result.limps == ["CO JTs"]
    assert [number for number, _ in result.skipped] == [6, 7, 8]
    assert result.total_loss > 0


def test_save_and_load(solution, tables, tmp_path):
    path = tmp_path / "solution.npz"
    solution.save(path)
    loaded = Solution.load(path, tables)
    np.testing.assert_array_equal(loaded.strategy, solution.strategy)
    assert advise(loaded, "SB", "A5s", "BTN:r").best == advise(solution, "SB", "A5s", "BTN:r").best


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_cli(solution, tables, tmp_path, capsys, lang):
    config = tmp_path / "game.json"
    config.write_text(json.dumps(solution.cfg.to_dict()))
    tables.save(tmp_path / "preflop_equity.npz")
    solution.save(tmp_path / "game.npz")
    assert solution.meta["model"] == asdict(RealizationModel())
    hands = tmp_path / "hands.csv"
    hands.write_text("hero,hand,actions,hero_action\nUTG,72o,,r\nCO,JTs,,c\nBB,AA,CO:c,r\nBB\n")
    base = ["--config", str(config), "--artifacts", str(tmp_path), "--lang", lang]
    for command in (
        ["advise", "--hero", "BB", "--hand", "AQo", "--actions", "UTG:r5"],
        ["advise", "--hero", "UTG", "--hand", "72o"],
        ["advise", "--hero", "BB", "--hand", "72o", "--actions", "BTN:r BB:r BTN:r"],
        ["chart", "--hero", "BTN"],
        ["review", str(hands)],
    ):
        assert preflop_coach.main(base + command) == 0
        assert "{" not in capsys.readouterr().out
    assert preflop_coach.main(base + ["advise", "--hero", "CO", "--hand", "AA", "--actions", "HJ:c"]) == 2


def test_locales_match():
    zh, en = (preflop_coach.load_text(lang) for lang in ("zh", "en"))
    assert zh.keys() == en.keys()
