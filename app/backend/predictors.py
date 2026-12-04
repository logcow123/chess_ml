"""Model loading and prediction.

Every predictor has one method, ``predict(board)``, which returns ``[(chess.Move, prob), ...]``
covering every legal move.
"""

from __future__ import annotations

import logging
from pathlib import Path

import chess
import torch

log = logging.getLogger("predictors")

MAIA2_CONFIG = Path(__file__).with_name("maia2_config.yaml")


class Maia2Predictor:
    """Pretrained Maia-2. Uses models/maia2/<type>_model.pt if it's there, else downloads it."""

    def __init__(self, folder: Path, maia_type: str, elo: int):
        from maia2 import inference
        from maia2 import model as maia_model
        from maia2.main import MAIA2Model
        from maia2.utils import create_elo_dict, get_all_possible_moves, parse_args

        weights = folder / f"{maia_type}_model.pt"
        if weights.exists():
            cfg = parse_args(str(MAIA2_CONFIG))
            self.model = MAIA2Model(len(get_all_possible_moves()), create_elo_dict(), cfg)
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            state = {k.removeprefix("module."): v for k, v in ckpt["model_state_dict"].items()}
            self.model.load_state_dict(state)
        else:
            log.info("  %s not found: downloading Maia-2 (%s) from Google Drive", weights, maia_type)
            folder.mkdir(parents=True, exist_ok=True)
            self.model = maia_model.from_pretrained(type=maia_type, device="cpu", save_root=str(folder))
        self.model.eval()
        self._inference = inference
        self.prepared = inference.prepare()
        self.elo = elo

    def predict(self, board: chess.Board):
        with torch.inference_mode():
            probs, _win = self._inference.inference_each(
                self.model, self.prepared, board.fen(), self.elo, self.elo)
        # maia2 0.10's inference_each also returns a phantom move (index 0 of its move
        # list, "a1h8"/"a8h1") with probability 0, so keep only the legal ones.
        legal = {m.uci(): m for m in board.legal_moves}
        return [(legal[uci], float(p)) for uci, p in probs.items() if uci in legal]


class ChessPredPredictor:
    """Your own model: a train.py checkpoint, loaded and run with the chesspred package
    (src/chesspred, on PYTHONPATH in Docker). Promotions are predicted as queen promotions."""

    def __init__(self, path: Path, elo: int):
        from chesspred.models import load_model, predict_all

        self.model = load_model(path, device="cpu")
        self._predict_all = predict_all
        self.elo = elo  # only used by Elo-conditioned models (elo: true in the config)

    def predict(self, board: chess.Board):
        rows = self._predict_all(self.model, board.fen(), self.elo, self.elo)
        return [(chess.Move.from_uci(uci), float(p)) for uci, _san, p in rows]


def load_models(model_specs, models_dir: Path, default_elo: int):
    """Load every model it can. Returns (predictors by id, the specs that loaded)."""
    predictors, loaded = {}, []
    for spec in model_specs:
        path = models_dir / spec["path"]
        if spec["kind"] == "chesspred" and not path.exists():
            log.info("Skipping %s: %s not found (copy the checkpoint there to enable it)",
                     spec["id"], path)
            continue
        log.info("Loading %s (%s) from %s", spec["id"], spec["kind"], path)
        try:
            if spec["kind"] == "maia2":
                predictor = Maia2Predictor(path, spec.get("maia_type", "rapid"), default_elo)
            elif spec["kind"] == "chesspred":
                predictor = ChessPredPredictor(path, default_elo)
            else:
                raise ValueError(f"unknown model kind {spec['kind']!r}")
            predictor.predict(chess.Board())  # warm-up, so the first real call is fast
            predictors[spec["id"]] = predictor
            loaded.append(spec)
        except Exception:
            log.exception("Failed to load %s, leaving it out", spec["id"])
    return predictors, loaded
