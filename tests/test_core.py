from environment import ram
from environment.driver import at_battle_menu, at_move_menu
from environment.sim.mechanics import type_mult as type_multiplier
from environment.gen1_data import MOVES, TYPE_IDS as T

from fake_mem import squirtle_vs_charmander


def test_move_table_matches_pokered():
    assert MOVES[33][0] == "TACKLE" and MOVES[33][2] == 35   # Gen 1 Tackle is 35 power
    assert MOVES[145][0] == "BUBBLE" and MOVES[145][3] == T["WATER"]
    assert len(MOVES) == 165


def test_gen1_type_chart_quirks():
    assert type_multiplier(T["WATER"], (T["FIRE"], T["FIRE"])) == 2.0
    assert type_multiplier(T["GHOST"], (T["PSYCHIC_TYPE"],)) == 0.0   # Gen 1 bug
    assert type_multiplier(T["ELECTRIC"], (T["WATER"], T["FLYING"])) == 4.0
    assert type_multiplier(T["NORMAL"], (T["ROCK"],)) == 0.5


def test_read_battle_state():
    s = ram.read_battle_state(squirtle_vs_charmander())
    assert s.player.hp == 30 and s.player.max_hp == 33 and s.player.level == 12
    assert s.enemy.types == (T["FIRE"], T["FIRE"])
    assert s.party_hp == [30]          # active mon HP comes from the battle struct
    assert not ram.player_won(s) and not ram.player_lost(s)


def test_win_and_loss_detection():
    s = ram.read_battle_state(squirtle_vs_charmander(enemy_hp=0))
    assert ram.player_won(s)


def test_menu_detection():
    mem = squirtle_vs_charmander()
    assert not at_battle_menu(mem)
    mem.write(ram.W_TOP_MENU_ITEM_Y, [0x0E, 9])
    mem.write(ram.W_MAX_MENU_ITEM, [1])
    mem.write(ram.W_TILE_MAP + 14 * 20 + 9, [ram.TILE_CURSOR])
    assert at_battle_menu(mem) and not at_move_menu(mem)
    mem.write(ram.W_TOP_MENU_ITEM_Y, [0x0C, 5])
    mem.write(ram.W_TILE_MAP + 13 * 20 + 5, [ram.TILE_CURSOR])
    assert at_move_menu(mem) and not at_battle_menu(mem)
