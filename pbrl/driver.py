"""Turns "use move N" into button presses and runs the game to the next decision.

The game asks for input in a few places during a battle. We recognise each by the
menu parameters the game writes before calling HandleMenuInput (pret/pokered,
engine/battle/core.asm and home/pokemon.asm):

* main battle menu  (FIGHT/PKMN/ITEM/RUN): top Y=0x0E, X=9 or 15, max item=1
* move menu:                               top Y=0x0C, X=5, items 1..N
* party menu (forced switch after faint):  top Y=1, X=0, max item=party count-1

Everything else (battle text, YES/NO prompts, move learning) is advanced by pressing A.
"""
from __future__ import annotations

from enum import Enum

from . import ram
from .emulator import fast_tick, tap

CHUNK = 4               # frames between checks
IDLE_PRESS_A = 90       # press A if nothing happened for this many frames
MAX_FRAMES = 60 * 120   # safety cap per turn (2 minutes of game time)


class Outcome(Enum):
    DECISION = "decision"   # at the battle menu, waiting for our move
    WON = "won"
    LOST = "lost"
    ENDED = "ended"         # battle ended some other way (ran, Whirlwind, ...)
    TIMEOUT = "timeout"


def _menu(emu):
    return (emu.read_u8(ram.W_TOP_MENU_ITEM_Y), emu.read_u8(ram.W_TOP_MENU_ITEM_X),
            emu.read_u8(ram.W_MAX_MENU_ITEM))


def at_battle_menu(emu) -> bool:
    y, x, mx = _menu(emu)
    if not (y == 0x0E and x in (9, 15) and mx == 1):
        return False
    # The cursor arrow must be drawn in the column the game is waiting on.
    return ram.tile(emu, x, 14) == ram.TILE_CURSOR or ram.tile(emu, x, 16) == ram.TILE_CURSOR


def at_move_menu(emu) -> bool:
    y, x, _ = _menu(emu)
    if not (y == 0x0C and x == 5):
        return False
    return any(ram.tile(emu, 5, r) == ram.TILE_CURSOR for r in range(13, 17))


def at_party_menu(emu) -> bool:
    y, x, mx = _menu(emu)
    if not (y == 1 and x == 0 and mx == max(emu.read_u8(ram.W_PARTY_COUNT) - 1, 0)):
        return False
    return any(ram.tile(emu, 0, 1 + 2 * i) == ram.TILE_CURSOR for i in range(6))


def text_waiting(emu) -> bool:
    return ram.tile(emu, 18, 16) == ram.TILE_DOWN_ARROW


def _move_cursor(emu, target: int) -> None:
    for _ in range(12):
        cur = emu.read_u8(ram.W_CURRENT_MENU_ITEM)
        if cur == target:
            return
        tap(emu, "down" if cur < target else "up", after=4)


class BattleDriver:
    def __init__(self, emu):
        self.emu = emu

    def choose_move(self, slot: int) -> None:
        """From the battle menu (or move menu), select move `slot` (0-3)."""
        emu = self.emu
        if at_battle_menu(emu):
            # FIGHT is the upper-left item: go left, up, then A.
            if emu.read_u8(ram.W_TOP_MENU_ITEM_X) == 15:
                tap(emu, "left")
            _move_cursor(emu, 0)
            tap(emu, "a", after=10)
            for _ in range(30):
                if at_move_menu(emu):
                    break
                fast_tick(emu, 2)
        if not at_move_menu(emu):
            return  # e.g. no PP left anywhere -> game auto-uses Struggle
        _move_cursor(emu, slot + 1)  # move menu items are 1-based (row 0 is the border)
        tap(emu, "a", after=4)

    def _pick_replacement(self) -> None:
        state = ram.read_battle_state(self.emu)
        alive = [i for i, h in enumerate(state.party_hp) if h > 0 and i != state.player_slot]
        if not alive:
            alive = [i for i, h in enumerate(state.party_hp) if h > 0] or [0]
        _move_cursor(self.emu, alive[0])
        tap(self.emu, "a", after=10)

    def advance(self) -> Outcome:
        """Run the game until our next decision or the end of the battle."""
        emu = self.emu
        idle = 0
        frames = 0
        while frames < MAX_FRAMES:
            if emu.read_u8(ram.W_IS_IN_BATTLE) == 0:
                return Outcome.ENDED
            s = ram.read_battle_state(emu)
            if ram.player_won(s):
                return Outcome.WON
            if ram.player_lost(s):
                return Outcome.LOST
            if at_battle_menu(emu):
                return Outcome.DECISION
            if at_party_menu(emu):
                self._pick_replacement()
                idle = 0
            elif at_move_menu(emu):
                tap(emu, "b")
            elif text_waiting(emu) or idle >= IDLE_PRESS_A:
                tap(emu, "a")
                idle = 0
            fast_tick(emu, CHUNK)
            frames += CHUNK
            idle += CHUNK
        return Outcome.TIMEOUT
