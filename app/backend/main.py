"""FastAPI app: four stateless routes plus the built frontend (docs/api-plan.md).

Run locally:   uvicorn app.backend.main:app --reload
In Docker:     docker compose up  →  http://localhost:8000
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import chess
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .bot import LEVELS, Bot
from .predictors import load_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

state: dict = {"predictors": {}, "models": [], "bot": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    torch.set_num_threads(config.TORCH_THREADS)
    state["predictors"], state["models"] = load_models(config.MODELS, config.MODELS_DIR, config.DEFAULT_ELO)
    if not state["models"]:
        log.warning("No models loaded: the app still runs, but there are no predictions.")
    state["bot"] = Bot()
    log.info("Ready: %d model(s) loaded: %s", len(state["models"]), [m["id"] for m in state["models"]])
    yield
    state["bot"].close()


app = FastAPI(title="Chess Move Predictor", lifespan=lifespan)


class PredictRequest(BaseModel):
    fen: str


class BotMoveRequest(BaseModel):
    fen: str
    level: str = config.DEFAULT_BOT_LEVEL


def parse_board(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise HTTPException(400, f"Invalid FEN: {e}")
    if not board.is_valid():
        raise HTTPException(400, "Invalid FEN: the position isn't legal")
    if board.is_game_over(claim_draw=False) or not any(board.legal_moves):
        raise HTTPException(400, "No legal moves: the game is already over")
    return board


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def get_config():
    loaded = [m["id"] for m in state["models"]]
    default = next((m for m in config.DEFAULT_MODEL_ORDER if m in loaded), loaded[0] if loaded else None)
    return {
        "models": [{"id": m["id"], "name": m["name"], "description": m["description"],
                    "tag": m.get("tag")} for m in state["models"]],
        "default_model": default,
        "top_k_options": config.TOP_K_OPTIONS,
        "default_top_k": config.DEFAULT_TOP_K,
        "bot_levels": config.BOT_LEVELS,
        "default_bot_level": config.DEFAULT_BOT_LEVEL,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    board = parse_board(req.fen)
    predictions, timings = {}, {}
    for model_id, predictor in state["predictors"].items():
        start = time.perf_counter()
        try:
            pairs = predictor.predict(board)
        except Exception:
            log.exception("Model %s crashed on %s", model_id, req.fen)
            raise HTTPException(500, f"Model {model_id} failed on this position")
        timings[model_id] = round((time.perf_counter() - start) * 1000, 1)
        rows = [{"uci": m.uci(), "san": board.san(m), "prob": round(float(p), 4)} for m, p in pairs]
        rows.sort(key=lambda r: r["prob"], reverse=True)
        predictions[model_id] = rows
    return {"fen": req.fen, "predictions": predictions, "timings_ms": timings}


@app.post("/api/bot-move")
def bot_move(req: BotMoveRequest):
    if req.level not in LEVELS:
        raise HTTPException(400, f"Unknown level {req.level!r}; use one of {list(LEVELS)}")
    board = parse_board(req.fen)
    try:
        move = state["bot"].move(board, req.level)
    except Exception:
        log.exception("Bot crashed on %s", req.fen)
        raise HTTPException(500, "The bot failed to move")
    return {"uci": move.uci(), "san": board.san(move)}


# --------------------------------------------------------------------------- frontend

if config.FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/", response_class=HTMLResponse)
    def no_frontend():
        return ("<h3>The API is running, but the frontend isn't built.</h3>"
                "<p>Run <code>npm run build</code> in app/frontend, or use "
                "<code>npm run dev</code> and open http://localhost:5173.</p>")
