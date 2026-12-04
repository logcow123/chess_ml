"""The bot opponent: Stockfish weakened with a low skill level, a shallow search
and a chance of playing a random legal move (docs/api-plan.md §6)."""

from __future__ import annotations

import logging
import os
import random
import shutil
import threading

import chess
import chess.engine

log = logging.getLogger("bot")

LEVELS = {  # placeholders: calibrate by playing 2–3 games against each
    "easy":   {"skill": 0, "depth": 1, "random_rate": 0.50},   # ~400
    "medium": {"skill": 0, "depth": 2, "random_rate": 0.20},   # ~800
    "hard":   {"skill": 3, "depth": 5, "random_rate": 0.05},   # ~1200
}


def find_stockfish() -> str | None:
    candidates = [os.environ.get("STOCKFISH_PATH"), shutil.which("stockfish"),
                  "/usr/games/stockfish", "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish"]
    return next((c for c in candidates if c and os.path.exists(c)), None)


class Bot:
    def __init__(self):
        self.path = find_stockfish()
        self.engine = None
        self.lock = threading.Lock()
        if self.path:
            self._start()
        else:
            log.warning("Stockfish not found: the bot will only play random moves. "
                        "Install it or set STOCKFISH_PATH.")

    def _start(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(self.path)
        log.info("Stockfish started: %s", self.engine.id.get("name", self.path))

    def move(self, board: chess.Board, level: str) -> chess.Move:
        cfg = LEVELS[level]
        if self.engine is None or random.random() < cfg["random_rate"]:
            return random.choice(list(board.legal_moves))
        with self.lock:
            try:
                return self._play(board, cfg)
            except chess.engine.EngineTerminatedError:
                log.warning("Stockfish stopped, restarting it")
                self._start()
                return self._play(board, cfg)

    def _play(self, board, cfg):
        self.engine.configure({"Skill Level": cfg["skill"]})
        return self.engine.play(board, chess.engine.Limit(depth=cfg["depth"])).move

    def close(self):
        if self.engine is not None:
            self.engine.quit()
