# API Plan: connecting the model to the frontend

> **Status:** v0.1 draft for review (2026-11-23). Planning only, nothing here is built yet.
> **Companion docs:** [`wireframes.html`](./wireframes.html) (screens S1–S7), [`roadmap.md`](./roadmap.md) (weeks 4–5), [`project_structure.md`](./project_structure.md)
> **Covers:** FastAPI backend in `app/backend/`, the contract the React frontend in `app/frontend/` codes against, storage, model loading, the Stockfish bot, and build order.

---

## 1. What the app needs to do

| Feature (from your request) | Screens | Backend pieces |
|---|---|---|
| A board where you play and see how well the model predicts your move | S2/S3 Play, S4 Sandbox | `POST /api/games/{id}/moves`, `POST /api/predict` |
| A chess bot to play against | S1 Setup, S2/S3 Play | Stockfish presets, bot reply returned in the same `/moves` call |
| Game review: predicted vs actual moves | S5 Game over, S6 Review | `GET /api/games/{id}/review` |
| Dropdowns for the model and for top-k (1 / 3 / 5) | top bar on every screen, S7 | `GET /api/models`, top 5 stored for every move so top-k is display-only |

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI["React app<br/>react-chessboard + chess.js"]
  end
  subgraph Docker["Docker container :8000"]
    API["FastAPI<br/>app/backend/main.py"]
    REG["Model registry<br/>(CPU PyTorch, loaded at startup)"]
    SF["Stockfish<br/>(python-chess engine)"]
    DB[("SQLite<br/>/app/data/app.db")]
    STATIC["Built frontend<br/>(static files)"]
  end
  UI -- "JSON /api/*" --> API
  UI -- "GET /" --> STATIC
  API --> REG
  API --> SF
  API --> DB
  REG -. "reads" .-> W[("models/ volume<br/>*.pt, maia2/")]
```

**Ground rules**

1. **The server owns the game.** The source of truth for every game is in SQLite. The frontend uses chess.js only for drag-and-drop legality, promotion prompts and instant feedback. A move only appears on screen for good once the server accepts it.
2. **Predictions are made from the position *before* your move and saved in the same transaction as your move.** The model never sees the move it's scoring, and a prediction can't be skipped or changed afterwards. This replaces the roadmap's separate `/game/{id}/log` call (§10).
3. **Every move is scored by every loaded model, and the top 5 are stored.** The model and top-k dropdowns then only change *what is shown*. Switching either one, mid-game or in review, is instant and never changes the saved game (§6).
4. **One container, one port.** FastAPI serves the API under `/api` and the built frontend at `/`. In development, Vite proxies `/api` to `localhost:8000`.

---

## 3. Model registry

The model dropdown is driven by a small manifest file, so adding a checkpoint means editing YAML, not code.

**`models/registry.yaml`** (lives in the mounted `models/` folder):

```yaml
default: resnet6x64_personal
max_k: 5                      # how many moves to store per prediction; the top-k dropdown can't exceed it
models:
  - id: resnet6x64_personal
    name: "ResNet 6×64 · personalized"
    kind: chesspred           # loaded with chesspred.models.load_model
    path: resnet6x64_personal.pt   # copy of models/runs/resnet_6x64_finetune_whopizza1/best.pt
    group: mine
    description: "Fine-tuned on whopizza1 · val top-1 51.5%"
  - id: resnet6x64_generic
    name: "ResNet 6×64 · generic"
    kind: chesspred
    path: resnet6x64_generic.pt    # copy of models/runs/resnet_6x64_lichess/best.pt
    group: mine
    description: "Lichess 900–1400 · val top-1 48.3%"
  - id: maia2_rapid
    name: "Maia-2 (rapid)"
    kind: maia2
    path: maia2               # save_root for maia2.model.from_pretrained
    group: comparison
    description: "Pretrained, off the shelf"
```

`uses_elo` and the parameter count are read from the checkpoint's config rather than typed in by hand. A model whose file is missing still appears in `GET /api/models` with `available: false` (shown disabled in S7).

**One interface for every model** (`app/backend/predictors.py`):

```python
class Predictor(Protocol):
    id: str
    uses_elo: bool
    def distribution(self, boards: list[chess.Board],
                     elos: list[tuple[int | None, int | None]]) -> list[dict[chess.Move, float]]:
        """Probability for every legal move in each position (batched)."""
```

- **`ChessPredPredictor`** wraps `chesspred.models.load_model`. It runs one batched forward pass with the legal-move mask and softmax and returns the full distribution, not just the top k.
- **`Maia2Predictor`** wraps `maia2.inference.inference_each` (as used in `notebooks/maia2_intro.ipynb`), which already returns a `{uci: prob}` dict. It needs Elo for both players; default both to the game's `player_elo`.

A single shared function turns a distribution into what the API returns, so ranks and probabilities are computed the same way for every model:

```python
def score(dist, board, k, actual: chess.Move | None) -> PlyPrediction
    # top-k sorted by prob, with SAN and UCI
    # actual_rank = 1 + number of moves with a higher probability
    # actual_prob = dist[actual]
```

**Change needed in `src/chesspred/models/__init__.py`:** today `predict()` returns `[(SAN, prob)]` for the top k only. The app also needs UCI (to draw arrows), the full distribution (for the rank of a move outside the top 5), and batching (for review). Add a `predict_distribution(model, boards, elos)` next to `predict()` and keep `predict()` as a thin wrapper so existing notebooks don't break.

**Promotions:** the encoding maps every promotion to a queen, so `e7e8n` and `e7e8q` share an index. For scoring, an underpromotion counts as matching the queen-promotion prediction. That's rare enough not to matter, but worth one line in the report.

---

## 4. Endpoints

All routes are under `/api`. Request and response bodies are JSON. The schemas are in §5.

### 4.1 Metadata (loaded once by the frontend)

| Method & path | Purpose | Response |
|---|---|---|
| `GET /api/health` | Liveness check for Docker and tests | `{status, models_loaded, stockfish: bool, version}` |
| `GET /api/models` | Fills the model dropdown | `ModelInfo[]` |
| `GET /api/bot/presets` | Fills the bot-strength control (S1) | `BotPreset[]` |
| `GET /api/config` | UI defaults | `{top_k_options: [1,3,5], default_top_k: 3, default_model, default_bot_preset, opening_user_moves: 8}` |

### 4.2 Stateless prediction (Sandbox, live mode, tests)

| Method & path | Purpose |
|---|---|
| `POST /api/predict` | One position, one model → top-k. Used by the Sandbox (S4) after every move. |
| `POST /api/predict/batch` | Many positions, one model. Used to re-score a game with a model added later, and by tests. Max 512 positions. |
| `POST /api/bot/move` | `{fen, preset}` → Stockfish move. For calibrating presets and an optional "bot replies" button in the Sandbox. |

```jsonc
// POST /api/predict
{ "fen": "r1bq1rk1/pp3ppp/2nbpn2/2pp4/3P4/2P1PNB1/PP1N1PPP/R2QKB1R w KQ - 4 8",
  "model_id": "resnet6x64_personal", "k": 3,
  "player_elo": null, "opponent_elo": null }     // only used when the model uses Elo

// 200
{ "model_id": "resnet6x64_personal", "fen": "...", "k": 3, "legal_count": 37, "latency_ms": 4.1,
  "moves": [ {"uci":"f1d3","san":"Bd3","prob":0.46,"rank":1},
             {"uci":"d4c5","san":"dxc5","prob":0.14,"rank":2},
             {"uci":"f3e5","san":"Ne5","prob":0.08,"rank":3} ] }
```

### 4.3 Games (Play vs Bot)

| Method & path | Purpose | Notes |
|---|---|---|
| `POST /api/games` | Start a game (S1 "Start game") | If you play Black, the response already includes the bot's first move. |
| `GET /api/games` | Game list for History and "Recent games" (S1) | `?limit=20&offset=0`; each item carries top-1 % for the default model. |
| `GET /api/games/{id}` | Full state, used to restore the board after a refresh | Moves, current FEN, status, and revealed predictions (none in `end_only` mode while the game is running). |
| `POST /api/games/{id}/moves` | **The main call.** Submit your move → prediction reveal + bot reply | See the turn flow in §7. |
| `GET /api/games/{id}/prediction` | Live/demo mode: the prediction for the position *before* you move | `?model_id=&k=`. Marks the current ply `seen_live = true` so it can be excluded from stats. |
| `POST /api/games/{id}/resign` | Resign | Returns the final `GameStatus`. |
| `POST /api/games/{id}/takeback` | *Optional (open question)* | Removes your last move and the bot's reply, along with their logged predictions. |
| `GET /api/games/{id}/review` | Review data (S6) | `?model_id=&k=`. Per-ply rows + summary. 409 if the game is still running. |
| `GET /api/games/{id}/pgn` | PGN download | Model predictions included as PGN comments, e.g. `{pred: Bd3 46%, dxc5 14%}`. |
| `GET /api/games/{id}/export.csv` | One row per user move, all models | For `results.md` and the final report. |
| `POST /api/games/import` | Sandbox "Score this PGN" (S4) | `{pgn, user_color}` → creates a finished game of mode `import`, scores every move of that color, returns its id so the UI can open Review. |

Draws (stalemate, threefold repetition, 50-move rule, insufficient material) are detected by python-chess after every move and returned in `status`. There's no draw-offer endpoint, since the bot wouldn't use it.

---

## 5. Schemas

Pydantic models in `app/backend/schemas.py`. Mirror them as TypeScript types in `app/frontend/src/api/types.ts` (or generate them from FastAPI's `/openapi.json` with `openapi-typescript`, which keeps the two in sync for free).

```ts
type Color = "white" | "black";
type RevealMode = "after_move" | "live" | "end_only";

interface ModelInfo {
  id: string; name: string; group: "mine" | "comparison";
  description: string; uses_elo: boolean; params: number | null;
  available: boolean; is_default: boolean;
}

interface BotPreset { id: string; label: string; approx_rating: number; is_default: boolean; }

interface MovePrediction { uci: string; san: string; prob: number; rank: number; }

interface PlyPrediction {          // one model's view of one of your moves
  model_id: string;
  top: MovePrediction[];           // always max_k (5) long, or the number of legal moves if fewer
  legal_count: number;
  actual_rank: number | null;      // null until the move is played
  actual_prob: number | null;
  latency_ms: number;
}

interface GameStatus {
  state: "active" | "finished";
  result: "1-0" | "0-1" | "1/2-1/2" | null;
  termination: "checkmate" | "resign" | "stalemate" | "repetition"
             | "fifty_move" | "insufficient_material" | null;
}

interface CreateGameRequest {
  mode: "bot";                     // "import" is created through /games/import
  user_color: Color | "random";
  bot_preset: string;              // e.g. "sf_1000"
  reveal_mode: RevealMode;
  player_elo?: number;             // for Elo-conditioned models; default from config
  start_fen?: string;              // optional, for practicing a position
}

interface GameState {
  id: string; created_at: string; mode: "bot" | "import";
  user_color: Color; bot_preset: string; reveal_mode: RevealMode; player_elo: number | null;
  fen: string; ply: number;        // ply = number of half-moves played
  moves: { ply: number; uci: string; san: string; by: "user" | "bot";
           predictions?: Record<string, PlyPrediction>; }[];
  status: GameStatus;
}

interface SubmitMoveRequest { ply: number; uci: string; }   // ply = what the client thinks the current ply is

interface MoveResult {
  user_move: { ply: number; uci: string; san: string };
  predictions: Record<string, PlyPrediction> | null;   // keyed by model_id; null in end_only mode
  bot_move: { ply: number; uci: string; san: string } | null;  // null if your move ended the game
  fen: string;                     // position after the bot's reply
  ply: number;
  status: GameStatus;
}

interface ReviewRow {
  ply: number; move_number: number; fen_before: string;
  uci: string; san: string;
  phase: "opening" | "middlegame" | "endgame";
  seen_live: boolean;
  prediction: PlyPrediction;       // for the requested model
}

interface ReviewSummary {
  model_id: string; k: number; user_moves: number;
  top1: { hits: number; pct: number };
  topk: { hits: number; pct: number };
  top1_excl_opening: { hits: number; total: number; pct: number };
  avg_actual_prob: number;
  by_phase: Record<"opening" | "middlegame" | "endgame", { top1_pct: number; topk_pct: number; n: number }>;
  excluded_live: number;           // moves left out because a live prediction was shown first
}

interface ReviewResponse { game: GameState; rows: ReviewRow[]; summary: ReviewSummary; }
```

**Errors.** Every error uses one shape, so the frontend needs a single handler:

```json
{ "error": { "code": "illegal_move", "message": "e2e5 is not legal in this position", "details": {"ply": 14} } }
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `illegal_move` | The move isn't legal in the server's position |
| 400 | `bad_fen` / `bad_pgn` | Unparseable input |
| 404 | `game_not_found` / `model_not_found` | Unknown id |
| 409 | `ply_mismatch` | The client's `ply` doesn't match the server's (a double-submit or stale tab). The response includes the current `GameState` so the UI can resync. |
| 409 | `not_your_turn` / `game_over` | Self-explanatory |
| 422 | `validation_error` | FastAPI request validation |
| 503 | `model_unavailable` / `engine_unavailable` | Checkpoint failed to load / Stockfish crashed |

---

## 6. Model and top-k dropdowns: how they behave

| Action | What happens | Server call? |
|---|---|---|
| Change **top-k** anywhere | Re-filter the stored top 5 and recompute the hit counts on the client | None |
| Change **model** during a game | Show that model's stored predictions. Each move was already scored by every loaded model, so the running accuracy for the whole game is correct immediately. | None |
| Change **model** in review | `GET /review?model_id=…` reads the stored predictions | One fast read |
| Review with a model **added after** the game was played | The backend notices the missing rows, scores the game with `/predict/batch` internally, caches the result, then responds | One call, under a second |

**Why score with every model on every move:** the alternative (only the selected model predicts) makes a mid-game switch messy, because half the game would be scored by one model and half by another. With two ResNets plus Maia-2, all of them together should take tens of milliseconds per move on a CPU. That's an estimate, so measure it in week 4. If Maia-2 turns out to be slow, set `score_all_models: false` in config and only the selected model predicts during play; review then fills in the others.

**Live/demo mode (S3):** `GET /prediction` returns the stored prediction for the current position (computed once and cached), and marks the ply `seen_live`. Those moves are excluded from the summary by default, since seeing the prediction first could change your move (`excluded_live` in the summary). The headline numbers then stay honest.

---

## 7. Turn flow

```mermaid
sequenceDiagram
  autonumber
  participant UI as React
  participant API as FastAPI
  participant M as Models
  participant SF as Stockfish
  participant DB as SQLite

  Note over UI: You drag Bg3. chess.js checks it's legal and the piece moves optimistically.
  UI->>API: POST /games/g_8f3a/moves {ply: 12, uci: "f4g3"}
  API->>DB: load game, check ply == 12 and it's your turn
  API->>M: distribution(board BEFORE your move), every model
  M-->>API: probabilities for all legal moves
  API->>API: apply f4g3, score rank and prob of your move
  API->>DB: insert ply 12 + predictions (one transaction)
  API->>SF: play(board, preset limits)
  SF-->>API: O-O
  API->>DB: insert ply 13 (bot)
  API-->>UI: MoveResult {predictions, bot_move, fen, status}
  Note over UI: Reveal card + dashed arrows (S2), then animate the bot's move
```

If the request fails, the UI snaps the piece back and shows the "Can't reach the server" state (S7). Because the client sends `ply`, retrying is safe: a duplicate gets `409 ply_mismatch` along with the real state instead of being applied twice.

**Bot thinking time:** to keep the UI responsive, the bot reply is part of the same response. Stockfish at the low presets returns in well under a second. If a preset ever needs real thinking time, split it into a second call (`POST /games/{id}/bot-move`) so the reveal can show before the bot answers. The wireframes already have a "thinking…" state for this.

---

## 8. Storage (SQLite)

`app/backend/store.py`, using the standard-library `sqlite3` module (or SQLModel if you'd rather have an ORM). The file lives at `/app/data/app.db`, which needs a **new volume** in `docker-compose.yml` (`./app_data:/app/data`) so games survive rebuilds. These games are your week 6 evaluation set.

```sql
CREATE TABLE games (
  id TEXT PRIMARY KEY,               -- "g_" + 8 hex chars
  created_at TEXT NOT NULL,
  mode TEXT NOT NULL,                -- bot | import
  user_color TEXT NOT NULL,
  bot_preset TEXT,
  reveal_mode TEXT NOT NULL,
  player_elo INTEGER,
  start_fen TEXT NOT NULL,
  status TEXT NOT NULL,              -- active | finished
  result TEXT, termination TEXT
);

CREATE TABLE plies (
  game_id TEXT NOT NULL REFERENCES games(id),
  ply INTEGER NOT NULL,              -- 0-based half-move index
  by TEXT NOT NULL,                  -- user | bot
  fen_before TEXT NOT NULL,
  uci TEXT NOT NULL, san TEXT NOT NULL,
  seen_live INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  PRIMARY KEY (game_id, ply)
);

CREATE TABLE predictions (
  game_id TEXT NOT NULL,
  ply INTEGER NOT NULL,
  model_id TEXT NOT NULL,
  top_json TEXT NOT NULL,            -- [{"uci","san","prob","rank"} × max_k]
  legal_count INTEGER NOT NULL,
  actual_rank INTEGER, actual_prob REAL,
  latency_ms REAL,
  PRIMARY KEY (game_id, ply, model_id)
);
```

Storing `fen_before` for every ply means any future model (Maia-3, a bigger ResNet) can be scored on your app games afterwards, which is what roadmap week 6 needs for the final comparison table.

**Game phase** is calculated when the data is read, not stored, so the definition can change. Put it in a shared `src/chesspred/phases.py` so `evaluate.py` and the app use **the same definition**:
- **Opening:** your first `opening_user_moves` moves (default 8; the roadmap still lists this as an open question).
- **Endgame:** total non-pawn material on the board (N/B = 3, R = 5, Q = 9, both sides) ≤ 26. This is a placeholder, so pick whatever `evaluate.py` uses.
- **Middlegame:** everything else.

---

## 9. Stockfish bot

`app/backend/engine.py`:

- One `chess.engine.SimpleEngine.popen_uci("/usr/games/stockfish")` started at app startup and closed at shutdown. Guard it with a `threading.Lock`, since a single local user doesn't need a pool.
- If the process dies, restart it once and otherwise return `503 engine_unavailable`.
- Presets live in `app/backend/bot_presets.yaml`. The values below are **placeholders to calibrate in week 4** by playing 3–5 games against each (roadmap decision #8):

```yaml
default: sf_1000
presets:
  - {id: sf_600,  label: "~600",  approx_rating: 600,  skill: 0, depth: 1, movetime_ms: 50}
  - {id: sf_800,  label: "~800",  approx_rating: 800,  skill: 0, depth: 2, movetime_ms: 50}
  - {id: sf_1000, label: "~1000", approx_rating: 1000, skill: 2, depth: 3, movetime_ms: 100}
  - {id: sf_1200, label: "~1200", approx_rating: 1200, skill: 5, depth: 5, movetime_ms: 100}
  - {id: sf_1500, label: "~1500", approx_rating: 1500, skill: 8, depth: 8, movetime_ms: 200}
```

- The backup bot (Maia-3 or Maia-2 at a set Elo) fits the same preset list as `{kind: maia, elo: 1000}`, so the frontend doesn't change if you switch.

---

## 10. Changes from the roadmap's endpoint list

| Roadmap (week 4) | This plan | Why |
|---|---|---|
| `POST /predict {fen}` | `POST /api/predict` (+ `/predict/batch`) | Same idea, plus `model_id` and `k`, and it returns UCI for arrows. |
| `POST /bot-move {fen, skill}` | Inside `POST /games/{id}/moves`. Stateless `POST /api/bot/move` kept for calibration. | One round trip per turn; the server knows the game. |
| `POST /game/{id}/log` | Removed: logging happens inside `/moves` | The client can't skip, fake or change a prediction, and there's no window where the prediction could leak. |
| `GET /game/{id}/summary` | `GET /api/games/{id}/review` (summary + per-move rows) | Review needs both; `?model_id&k` makes the dropdowns work. |

---

## 11. Backend file layout

```
app/backend/
├── main.py            # create_app(): routers, startup/shutdown (load models, start Stockfish), static files + SPA fallback
├── config.py          # paths, max_k, score_all_models, opening_user_moves (env-var overrides)
├── schemas.py         # Pydantic request/response models (§5)
├── predictors.py      # Predictor protocol, ChessPredPredictor, Maia2Predictor, score()
├── registry.py        # reads models/registry.yaml, loads and warms up models
├── engine.py          # Stockfish wrapper + presets
├── games.py           # game logic: create, apply move, game-over detection, takeback
├── review.py          # review rows + summary, rescoring missing models
├── store.py           # SQLite schema + queries
├── routers/
│   ├── meta.py        # /health, /models, /bot/presets, /config
│   ├── predict.py     # /predict, /predict/batch, /bot/move
│   └── games.py       # /games/*
└── bot_presets.yaml
```

**Frontend side** (for reference, details in a later doc): Vite + React + TypeScript, `react-chessboard` + `chess.js`, an `src/api/` folder with `client.ts` (fetch wrapper + error handling) and `types.ts`, and pages `Setup`, `Play`, `Sandbox`, `Review` matching wireframes S1–S6. The selected model and top-k are kept in a small global store (React context) and saved to `localStorage`.

**CPU inference settings:** call `torch.set_num_threads(4)` and use `torch.inference_mode()`. Run one dummy prediction per model at startup so the first real move isn't slow. TorchScript/ONNX export is only needed if loading turns out to be slow; at 8.8M parameters it shouldn't be.

---

## 12. Testing

| Test | What it checks |
|---|---|
| `tests/backend/test_predict.py` | `/predict` returns `k` legal moves in UCI and SAN, probabilities sorted and summing to ≤ 1, and `k` larger than the legal-move count is handled (e.g. a position with 2 legal moves). |
| `test_scoring.py` | `actual_rank` and `actual_prob` are right for a move inside and outside the top 5; promotions; Black-to-move positions (the board flip). |
| `test_game_flow.py` | A scripted full game through the API (Scholar's mate, a stalemate, a resignation) ends with the right `status`, and the review summary matches a hand count. |
| `test_concurrency.py` | Sending the same move twice → second call is `409 ply_mismatch`, and only one row is stored. |
| `test_import.py` | Importing one of your chess.com PGNs scores every move of the chosen color. |
| Parity check | The app's top-1 on your test-split games equals `evaluate.py`'s number for the same model. This catches encoding or masking drift between training and serving. |

Run Stockfish-dependent tests only when the binary exists (`pytest.mark.skipif`), so they can run on the training machine too.

---

## 13. Build order (roadmap weeks 4–5)

| When | Step | Done when |
|---|---|---|
| Wed Nov 25 | Copy the two `best.pt` checkpoints into `models/`, write `registry.yaml`, add `predict_distribution()` + `score()` | A script prints the top 5 for any FEN with both ResNets and Maia-2 |
| Thu–Fri Nov 26–27 *(Thanksgiving, light)* | `/health`, `/models`, `/config`, `/predict` | `curl /api/predict` works in Docker |
| Sat–Sun Nov 28–29 | SQLite store, `POST /games`, `POST /games/{id}/moves` with Stockfish presets | A full game plays through curl |
| Mon–Tue Nov 30–Dec 1 | `/review`, `/pgn`, `/export.csv`, backend tests, preset calibration | **Roadmap week 4 done:** `docker compose up` + a scripted game + summary |
| Wed–Fri Dec 2–4 | Frontend: Setup (S1), Play (S2 or S3), the dropdowns | You can play a game in the browser |
| Sat–Mon Dec 5–7 | Game over (S5), Review (S6), multi-stage Dockerfile | Review works end to end in one container |
| Tue Dec 8 | Sandbox (S4) if time allows, edge cases → **feature freeze** | |

The Sandbox (S4), PGN import and live mode are the first things to drop if time runs short. Everything they need on the backend (`/predict`, `/games/import`) is small.

---

## 14. Open questions for you

1. **Layout:** S2 (side panel) or S3 (focus board + strip), or S2 on desktop that collapses into S3 on narrow screens?
2. **Prediction visibility:** keep three options (after my move / live / end only), or just "after my move" plus a demo toggle?
3. **Sandbox:** is it what you meant by "a chessboard where you play and see how well the model predicts", or did you mean the bot game? If the latter, the Sandbox becomes a stretch goal.
4. **Maia-2 in the dropdown:** include it as a "Comparison" model? That adds the `maia2` package (and its dependencies) to the Docker image.
5. **Takebacks:** allow them? The plan supports them, but every takeback throws away a logged prediction.
6. **Score the bot's moves too?** Cheap to add (a "what would a ~1000 human play here" view in review), but it doubles the stored predictions.
7. **Opening definition:** fixed first 8 of your moves, or "until you leave a known line"? This should match `evaluate.py`.
8. **Clock:** untimed only (assumed here), or add a time control?
