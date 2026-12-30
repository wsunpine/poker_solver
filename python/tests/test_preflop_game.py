import random
from itertools import combinations

import numpy as np
import pytest
from algorithms.preflop_equity import class_combo_counts, evaluate, removal_matrix
from games.preflop_holdem import (
    CALL,
    CLASS_INDEX,
    FOLD,
    HAND_CLASSES,
    RAISE,
    PreflopConfig,
    build_tree,
    parse_hand,
)
from games.river_holdem import evaluate_5


def test_parse_hand():
    for text, name in [("AsKd", "AKo"), ("kdas", "AKo"), ("5hAh", "A5s"), ("tt", "TT"), ("9ts", "T9s")]:
        assert HAND_CLASSES[parse_hand(text)] == name
    for bad in ("AK", "AAs", "AsAs", "1Ks", "A", "AsKx"):
        with pytest.raises(ValueError):
            parse_hand(bad)


@pytest.mark.parametrize("cap", [2, 3])
def test_tree_invariants(cap):
    cfg = PreflopConfig(max_flop_players=cap)
    nodes = build_tree(cfg)
    assert set(nodes[0].children) == {FOLD, RAISE}
    for node in nodes:
        assert max(node.invested) <= cfg.stack
        if node.is_terminal:
            assert 1 <= len(node.live) <= cap
            if len(node.live) > 1:
                assert len({node.invested[p] for p in node.live}) == 1
        else:
            assert node.actor in node.live and FOLD in node.children
            assert len(node.children) >= 2
            for action, child in node.children.items():
                paid = nodes[child].invested[node.actor]
                if action == CALL:
                    assert paid == max(node.invested)
                if action == RAISE:
                    assert paid > max(node.invested)


def test_config_validation():
    for bad in ({"open_size": 0.5}, {"max_flop_players": 4}, {"rake": 1.0}, {"threebet_ip": 1}):
        with pytest.raises(ValueError):
            PreflopConfig(**bad)


def test_evaluator_matches_reference():
    rng = random.Random(1)
    hands = [rng.sample(range(52), 7) for _ in range(300)]
    # Random hands rarely contain these.
    hands += [[0, 1, 2, 3, 20, 24, 28], [48, 0, 4, 8, 12, 21, 30], [32, 36, 40, 44, 48, 1, 2],
              [0, 1, 2, 4, 5, 6, 8], [0, 1, 4, 5, 8, 9, 48]]
    reference = [
        max(evaluate_5([c % 4 * 13 + c // 4 for c in five]) for five in combinations(h, 5))
        for h in hands
    ]
    scores = evaluate(np.array(hands))
    for i, j in combinations(range(len(hands)), 2):
        expected = (reference[i] > reference[j]) - (reference[i] < reference[j])
        assert np.sign(scores[i] - scores[j]) == expected


def test_card_removal():
    removal = removal_matrix()
    np.testing.assert_allclose(removal.sum(axis=1), 1)
    assert removal[CLASS_INDEX["AA"], CLASS_INDEX["AA"]] == pytest.approx(1 / 1225)
    assert removal[CLASS_INDEX["AKs"], CLASS_INDEX["AA"]] == pytest.approx(3 / 1225)
    assert class_combo_counts().sum() == 1326


def test_equities(tables):
    known = [("AA", "KK", 0.82), ("AKs", "QQ", 0.46), ("AKo", "22", 0.474), ("72o", "AA", 0.118)]
    for hero, villain, value in known:
        got = tables.heads_up[CLASS_INDEX[hero], CLASS_INDEX[villain]]
        assert got == pytest.approx(value, abs=0.025)
    np.testing.assert_allclose(tables.heads_up + tables.heads_up.T, 1, atol=1e-5)

    def share(hero, first, second):
        factors = tables.multiway[CLASS_INDEX[hero]]
        return float(factors[:, CLASS_INDEX[first]] @ factors[:, CLASS_INDEX[second]])

    for a, b, c in [("AA", "KK", "QQ"), ("AKs", "QQ", "JTs")]:
        assert share(a, b, c) + share(b, a, c) + share(c, a, b) == pytest.approx(1, abs=0.04)
