"""Thin layer over NousResearch/pokemon-agent's PyBoy emulator.

We use the emulator class in-process (not the HTTP server) because training needs
thousands of steps per second. `fast_tick` skips rendering, which is the main cost.
"""
from __future__ import annotations


def make_emulator(rom_path: str, watch: bool = False):
    """watch=True opens a window at normal speed (for demos); otherwise headless and unthrottled."""
    from pokemon_agent.emulator import PyBoyEmulator

    emu = PyBoyEmulator()
    emu.load(rom_path)
    emu.watch = watch
    if watch:
        from pyboy import PyBoy
        emu._pyboy.stop(save=False)
        emu._pyboy = PyBoy(emu.rom_path, window="SDL2")
        emu._pyboy.set_emulation_speed(1)
    else:
        try:  # PyBoy 2.x: run as fast as possible
            emu._pyboy.set_emulation_speed(0)
        except Exception:
            pass
    return emu


def fast_tick(emu, frames: int) -> None:
    """Advance `frames` frames without rendering the screen."""
    pb = getattr(emu, "_pyboy", None)
    if pb is not None and frames > 0:
        pb.tick(frames, getattr(emu, "watch", False))
        emu.frame_count += frames
    else:
        emu.tick(frames)


def tap(emu, button: str, hold: int = 2, after: int = 6) -> None:
    """Press and release a button, then let a few frames pass."""
    pb = getattr(emu, "_pyboy", None)
    if pb is not None:
        pb.button_press(button)
        fast_tick(emu, hold)
        pb.button_release(button)
    else:
        emu.press(button, hold)
    fast_tick(emu, after)
