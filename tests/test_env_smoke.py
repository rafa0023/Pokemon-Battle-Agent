"""Runs the env and MaskablePPO end to end against a fake game (no ROM needed)."""
import numpy as np

import pbrl.env as env_mod
from pbrl import ram
from pbrl.driver import Outcome
from pbrl.features import expected_damage_score

from fake_mem import squirtle_vs_charmander


class FakeEmu:
    def __init__(self, rom, watch=False):
        self.mem = squirtle_vs_charmander(enemy_hp=30)
        self.frame_count = 0

    def load_state(self, path):
        self.mem = squirtle_vs_charmander(enemy_hp=30)

    def read_u8(self, a):
        return self.mem.read_u8(a)

    def read_range(self, a, n):
        return self.mem.read_range(a, n)

    def tick(self, n):
        pass

    def close(self):
        pass


class FakeDriver:
    """Our move deals damage proportional to its greedy score; enemy hits back for 4."""

    def __init__(self, emu):
        self.emu = emu

    def choose_move(self, slot):
        s = ram.read_battle_state(self.emu)
        dmg = int(max(expected_damage_score(s.player.moves[slot], s.player, s.enemy), 0) / 8)
        hp = max(s.enemy.hp - dmg, 0)
        self.emu.mem.write(ram.W_ENEMY_MON + 1, hp.to_bytes(2, "big"))
        if hp:
            php = max(s.player.hp - 4, 0)
            self.emu.mem.write(ram.W_BATTLE_MON + 1, php.to_bytes(2, "big"))

    def advance(self):
        s = ram.read_battle_state(self.emu)
        if ram.player_won(s):
            return Outcome.WON
        if ram.player_lost(s):
            return Outcome.LOST
        return Outcome.DECISION


def make_fake_env(tmp_path, monkeypatch):
    (tmp_path / "a.state").write_bytes(b"")
    monkeypatch.setattr(env_mod, "make_emulator", FakeEmu)
    monkeypatch.setattr(env_mod, "BattleDriver", FakeDriver)
    monkeypatch.setattr(env_mod, "at_battle_menu", lambda emu: True)
    monkeypatch.setattr(env_mod, "fast_tick", lambda emu, n: None)
    return env_mod.RedBattleEnv("fake.gb", str(tmp_path))


def test_env_episode(tmp_path, monkeypatch):
    env = make_fake_env(tmp_path, monkeypatch)
    from gymnasium.utils.env_checker import check_env
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(0)
        total += r
        done = term or trunc
    assert info["outcome"] in ("won", "lost")


def test_maskable_ppo_runs(tmp_path, monkeypatch):
    from sb3_contrib import MaskablePPO
    env = make_fake_env(tmp_path, monkeypatch)
    model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, seed=0, verbose=0)
    model.learn(256)
    obs, _ = env.reset(seed=1)
    act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
    assert env.action_masks()[int(act)]
