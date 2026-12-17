"""Play Pokémon Red in a window, and save an emulator state when you close it.

    python environment/scripts/play.py --rom red.gb --out states/start/route1_grass.state
    python environment/scripts/play.py --rom red.gb --load states/start/progress.state --out states/start/route1_grass.state

Controls (PyBoy): arrows = D-pad, A = A button, S = B button, Enter = Start,
Backspace = Select, Space = fast-forward (hold), Esc or closing the window = quit and save.
"""
import argparse
import os

from pyboy import PyBoy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--out", required=True, help="where to write the state when you quit")
    ap.add_argument("--load", help="state file to start from")
    a = ap.parse_args()

    pb = PyBoy(a.rom, window="SDL2")
    if a.load:
        with open(a.load, "rb") as f:
            pb.load_state(f)
    print(__doc__)
    while pb.tick():
        pass
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pb.save_state(f)
    print(f"saved state -> {a.out}")
    pb.stop(save=False)


if __name__ == "__main__":
    main()
