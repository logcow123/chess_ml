"""API tests (docs/api-plan.md §9). They run against whatever models are in models/.

    docker compose exec app python -m pytest tests/test_api.py -q
"""

import chess
import pytest
from fastapi.testclient import TestClient

from app.backend.main import app

WHITE_TO_MOVE = "r1bq1rk1/pp3ppp/2nbpn2/2pp4/3P4/2P1PNB1/PP1N1PPP/R2QKB1R w KQ - 4 8"
BLACK_TO_MOVE = "r1bqk2r/pp3ppp/2nbpn2/2pp4/3P4/2P1PNB1/PP1N1PPP/R2QKB1R b KQkq - 3 7"
PROMOTION = "8/4P1k1/8/8/8/8/6K1/8 w - - 0 1"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_config(client):
    cfg = client.get("/api/config").json()
    ids = [m["id"] for m in cfg["models"]]
    assert ids, "no models loaded"
    assert cfg["default_model"] in ids
    assert [lvl["id"] for lvl in cfg["bot_levels"]] == ["easy", "medium", "hard"]


@pytest.mark.parametrize("fen", [WHITE_TO_MOVE, BLACK_TO_MOVE, PROMOTION])
def test_predict(client, fen):
    board = chess.Board(fen)
    # from→to models list a promotion once (as a queen), so compare on the first 4 characters
    legal = {m.uci()[:4] for m in board.legal_moves}
    res = client.post("/api/predict", json={"fen": fen}).json()
    ids = [m["id"] for m in client.get("/api/config").json()["models"]]
    assert set(res["predictions"]) == set(ids)
    for model_id, rows in res["predictions"].items():
        assert {r["uci"][:4] for r in rows} == legal, model_id
        probs = [r["prob"] for r in rows]
        assert abs(sum(probs) - 1) < 0.02, model_id
        assert probs == sorted(probs, reverse=True), model_id
        for r in rows:
            assert board.san(chess.Move.from_uci(r["uci"])) == r["san"]


@pytest.mark.parametrize("level", ["easy", "medium", "hard"])
def test_bot_move(client, level):
    for fen in (chess.STARTING_FEN, BLACK_TO_MOVE):
        res = client.post("/api/bot-move", json={"fen": fen, "level": level}).json()
        assert chess.Move.from_uci(res["uci"]) in chess.Board(fen).legal_moves


def test_bad_fen(client):
    assert client.post("/api/predict", json={"fen": "not a fen"}).status_code == 400
    assert client.post("/api/bot-move", json={"fen": "not a fen", "level": "easy"}).status_code == 400


def test_bad_level(client):
    r = client.post("/api/bot-move", json={"fen": chess.STARTING_FEN, "level": "grandmaster"})
    assert r.status_code == 400


def test_game_over(client):
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert client.post("/api/predict", json={"fen": mate}).status_code == 400
