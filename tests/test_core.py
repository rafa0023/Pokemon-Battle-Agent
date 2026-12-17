from environment.sim.mechanics import type_mult as type_multiplier
from environment.gen1_data import MOVES, TYPE_IDS as T


def test_move_table_matches_pokered():
    assert MOVES[33][0] == "TACKLE" and MOVES[33][2] == 35   # Gen 1 Tackle is 35 power
    assert MOVES[145][0] == "BUBBLE" and MOVES[145][3] == T["WATER"]
    assert len(MOVES) == 165


def test_gen1_type_chart_quirks():
    assert type_multiplier(T["WATER"], (T["FIRE"], T["FIRE"])) == 2.0
    assert type_multiplier(T["GHOST"], (T["PSYCHIC_TYPE"],)) == 0.0   # Gen 1 bug
    assert type_multiplier(T["ELECTRIC"], (T["WATER"], T["FLYING"])) == 4.0
    assert type_multiplier(T["NORMAL"], (T["ROCK"],)) == 0.5

