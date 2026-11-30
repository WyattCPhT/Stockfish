#!/usr/bin/env python3
"""UCI-level tests for the configurable play-style preferences (src/style.h).

Covers:
  1. every style preference is registered as a UCI spin option with the
     documented range and a neutral default of 0,
  2. every preference accepts its extreme values and the engine keeps
     searching normally with the preference at either extreme,
  3. all preferences can be enabled at once,
  4. selected preferences measurably change the engine's best move in a
     fixed-node search (deterministic end-to-end wiring check).

Usage: python3 tests/style_preferences.py --stockfish-path ./stockfish
"""

import argparse
import os
import re
import subprocess
import sys

# UCI name -> (min, max); defaults are 0 for every slider. Signed sliders
# (negative values allowed) match src/engine.cpp.
STYLE_OPTIONS = {
    "Prefer Closed Positions": (0, 100),
    "Queen Retention": (0, 100),
    "Aggression": (0, 100),
    "Prophylaxis": (0, 100),
    "Simplification": (-100, 100),
    "Play For Win": (0, 100),
    "King Attack": (0, 100),
    "Pawn Storm": (0, 100),
    "Opposite Wings": (0, 100),
    "Piece Preference": (-100, 100),
    "Rook Activity": (0, 100),
    "Bishop Pair": (0, 100),
    "Space": (0, 100),
    "Centre Control": (-100, 100),
    "Pawn Weaknesses": (0, 100),
    "Pawn Tension": (0, 100),
    "Development": (0, 100),
    "Own King Safety": (0, 100),
    "King Activity": (0, 100),
    "Mobility": (0, 100),
    "Outposts": (0, 100),
    "Passed Pawns": (0, 100),
    "Risk": (-100, 100),
    "Defence": (0, 100),
    "Play For Draw": (0, 100),
    "Novelty": (0, 100),
}

# Deterministic end-to-end checks: with a fixed node budget and one thread,
# enabling the preference at its maximum must change the best move to a
# different one. (option, fen, nodes, bestmove at 0, bestmove at 100)
E2E_CASES = [
    ("Prefer Closed Positions", "4k3/8/8/4p3/8/8/4P3/4K3 w - -", "3000", "e1d2", "e2e4"),
    ("Queen Retention", "4k3/P7/8/8/8/8/8/4K3 w - -", "3000", "e1f1", "a7a8q"),
    ("Simplification", "3qk3/8/8/8/8/8/8/3QK3 w - -", "3000", "d1h5", "d1d8"),
    ("Rook Activity", "4k3/8/8/8/8/8/8/R3K3 w - -", "3000", "e1f2", "e1e2"),
    ("Space", "4k3/8/8/8/1P6/8/8/4K3 w - -", "3000", "e1f1", "e1e2"),
    ("King Activity", "4k3/8/8/8/8/8/4K3/8 w - -", "3000", "e2f2", "e2d3"),
    ("Passed Pawns", "4k3/8/2P5/8/8/8/8/4K3 w - -", "3000", "e1d2", "c6c7"),
    ("Risk", "4k3/8/8/3n4/8/2N5/8/4K3 w - -", "3000", "e1f1", "c3d5"),
    ("Defence", "4k3/8/8/8/8/2r5/2N5/4K3 w - -", "3000", "e1d2", "c2d4"),
]

LEGAL_MOVE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
OPTION_LINE = re.compile(
    r"^option name (.+) type spin default (\S+) min (\S+) max (\S+)$"
)


class Engine:
    def __init__(self, path):
        self.process = subprocess.Popen(
            [os.path.abspath(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        self.send("uci")
        self.uci_options = {}
        for line in self.lines_until("uciok"):
            m = OPTION_LINE.match(line)
            if m:
                self.uci_options[m.group(1)] = (
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                )

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def lines_until(self, token):
        for line in self.process.stdout:
            line = line.strip()
            if line.startswith(token):
                return
            yield line

    def search(self, fen, nodes, settings):
        for name, value in settings.items():
            self.send(f"setoption name {name} value {value}")
        self.send(f"position fen {fen}")
        self.send(f"go nodes {nodes}")
        for line in self.process.stdout:
            line = line.strip()
            if line.startswith("bestmove"):
                return line.split()[1]
        return None

    def quit(self):
        try:
            self.send("quit")
            self.process.wait(timeout=10)
        except Exception:
            self.process.kill()


class Suite:
    def __init__(self):
        self.groups = 0
        self.failed_groups = 0
        self.failed = False

    def begin(self, name):
        self.failed = False
        print(f"== {name}")

    def check(self, ok, what):
        print(("   ok:   " if ok else "   FAIL: ") + what)
        self.failed |= not ok

    def end(self):
        self.groups += 1
        if self.failed:
            self.failed_groups += 1
        print("   RESULT: " + ("FAIL" if self.failed else "pass"))


def settings_with(**overrides):
    """All style preferences at their neutral default, then overrides."""
    settings = {"Threads": 1, "Hash": 16}
    settings.update({name: 0 for name in STYLE_OPTIONS})
    settings.update(overrides)
    return settings


def test_uci_surface(engine, suite):
    suite.begin("UCI registration")
    for name, (lo, hi) in STYLE_OPTIONS.items():
        if name not in engine.uci_options:
            suite.check(False, f'"{name}" is registered')
            continue
        default, omin, omax = engine.uci_options[name]
        suite.check(
            (default, omin, omax) == (0, lo, hi),
            f'"{name}" is spin default 0 min {lo} max {hi} '
            f"(found default {default} min {omin} max {omax})",
        )
    suite.end()


def test_extremes(engine, suite):
    suite.begin("Extreme settings search cleanly")
    for name, (lo, hi) in STYLE_OPTIONS.items():
        for value in (lo, hi):
            move = engine.search(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
                200,
                settings_with(**{name: value}),
            )
            suite.check(
                move is not None and LEGAL_MOVE.match(move) is not None,
                f'"{name}" = {value}: bestmove {move}',
            )
    suite.end()


def test_all_enabled(engine, suite):
    suite.begin("All preferences enabled at once")
    base = settings_with(**{name: hi for name, (_, hi) in STYLE_OPTIONS.items()})
    for fen in (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -",
    ):
        move = engine.search(fen, 2000, base)
        suite.check(
            move is not None and LEGAL_MOVE.match(move) is not None, f"bestmove {move} in {fen}"
        )
    suite.end()


def test_e2e_preference_effect(engine, suite):
    suite.begin("Preferences change best move (end-to-end)")
    for name, fen, nodes, off_move, on_move in E2E_CASES:
        got_off = engine.search(fen, nodes, settings_with(**{name: 0}))
        got_on = engine.search(fen, nodes, settings_with(**{name: 100}))
        suite.check(
            got_off == off_move and got_on == on_move and off_move != on_move,
            f'"{name}": bestmove {got_off} -> {got_on} (expected {off_move} -> {on_move})',
        )
    suite.end()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stockfish-path", default="./stockfish")
    args = parser.parse_args()

    engine = Engine(args.stockfish_path)
    suite = Suite()

    test_uci_surface(engine, suite)
    test_extremes(engine, suite)
    test_all_enabled(engine, suite)
    test_e2e_preference_effect(engine, suite)

    engine.quit()
    print(f"\n{suite.groups - suite.failed_groups}/{suite.groups} test groups passed")
    sys.exit(0 if suite.failed_groups == 0 else 1)


if __name__ == "__main__":
    main()
