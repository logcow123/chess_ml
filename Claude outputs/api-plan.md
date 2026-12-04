# API Plan: connecting the model to the frontend

> **Status:** v0.2 draft (2026-11-23). Planning only, nothing here is built yet.
> **Companion docs:** [`wireframes.html`](./wireframes.html) (screens S1–S6), [`roadmap.md`](./roadmap.md) (weeks 4–5)
> **Guiding rule:** simple over robust. This is a university demo of the models, not a production app.

---

## 1. Decisions (from the v0.1 review)

| Decision | Effect on the design |
|---|---|
| **Predict with every model, show only the selected one** | One `/predict` call returns every model's predictions. The Model and Top-k dropdowns just change what's displayed. |
| **Nothing is saved** | No database, no game history, no game IDs. The current game lives in the browser's memory, and refreshing the page starts over. |
| **The board is the main focus** | Board-centered layout with the prediction strip underneath (wireframes S2). |
| **Bot presets: Easy ~400, Medium ~800, Hard ~1200** | Three Stockfish settings, calibrated by playing (§6). |
| **Arrows all one width** | Purely a frontend detail; the API returns probabilities and the UI ignores them when drawing arrows. |
| **Probability list in Analysis mode** | Analysis uses the same `/predict` endpoint as Play. |

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI["React app<br/>react-chessboard + chess.js<br/>(holds the whole game)"]
  end
  subgraph Docker["Docker container :8000"]
    API["FastAPI (stateless)"]
    M["Models on CPU<br/>2 × ResNet + Maia-2"]
    SF["Stockfish"]
    STATIC["Built frontend files"]
  end
  UI -- "POST /api/predict" --> API
  UI -- "POST /api/bot-move" --> API
  UI -- "GET /" --> STATIC
  API --> M
  API --> SF
```

**Who does what**

| Browser (React + chess.js) | Server (FastAPI) |
|---|---|
| The game itself: board, move legality, check/checkmate/stalemate/draw detection, undo | Runs every model on a position |
| The list of your moves and each model's prediction for them | Picks the bot's move with Stockfish |
| Scoring: hit or miss, rank, top-1/top-k counts, review screen | Serves the built frontend |

The server is **stateless**: every request carries a FEN, and it remembers nothing between calls. That removes the database, game IDs, sessions and sync problems.

---

## 3. Endpoints

Four endpoints, all under `/api`.

| Method & path | Used by | Purpose |
|---|---|---|
| `GET /api/health` | Docker, quick checks | `{"status": "ok"}` |
| `GET /api/config` | App start-up | Model list, bot levels, top-k options and defaults |
| `POST /api/predict` | Play (start of every turn), Analysis (every position) | All models' probabilities for every legal move |
| `POST /api/bot-move` | Play (after every move of yours) | Stockfish's reply at the chosen level |

### `GET /api/config`

```json
{
  "models": [
    {"id": "resnet_personal", "name": "ResNet 6×64 · personalized", "description": "Fine-tuned on whopizza1 · val top-1 51.5%"},
    {"id": "resnet_generic",  "name": "ResNet 6×64 · generic",      "description": "Lichess 900–1400 · val top-1 48.3%"},
    {"id": "maia2_rapid",     "name": "Maia-2 (rapid)",             "description": "Pretrained, off the shelf"}
  ],
  "default_model": "resnet_personal",
  "top_k_options": [1, 3, 5],
  "default_top_k": 3,
  "bot_levels": [
    {"id": "easy",   "name": "Easy",   "approx_elo": 400},
    {"id": "medium", "name": "Medium", "approx_elo": 800},
    {"id": "hard",   "name": "Hard",   "approx_elo": 1200}
  ],
  "default_bot_level": "medium"
}
```

### `POST /api/predict`

Request:

```json
{ "fen": "r1bq1rk1/pp3ppp/2nbpn2/2pp4/3P4/2P1PNB1/PP1N1PPP/R2QKB1R w KQ - 4 8" }
```

Response: for **every model**, **every legal move**, sorted from most to least likely:

```json
{
  "fen": "r1bq1rk1/pp3ppp/...",
  "predictions": {
    "resnet_personal": [
      {"uci": "f1d3", "san": "Bd3",  "prob": 0.46},
      {"uci": "d4c5", "san": "dxc5", "prob": 0.14},
      {"uci": "f3e5", "san": "Ne5",  "prob": 0.08}
    ],
    "resnet_generic": [ ... ],
    "maia2_rapid":    [ ... ]
  }
}
```

*(The lists are shortened here. The real ones contain every legal move, typically 20–40.)*

**Why return every legal move instead of just the top 5?** It's simpler on both ends. The server has no `k` parameter, and the browser can always find the rank and probability of the move you played, even if it was the model's 17th choice. A position has about 30 legal moves, so three models come to roughly 90 small objects, which is nothing.

### `POST /api/bot-move`

```json
// request
{ "fen": "r1bqk2r/pp3ppp/2nbpn2/2pp4/3P4/2P1PNB1/PP1N1PPP/R2QKB1R b KQkq - 3 7", "level": "medium" }
// response
{ "uci": "e8g8", "san": "O-O" }
```

### Errors

Use FastAPI's built-in `HTTPException`, which returns `{"detail": "..."}`:

| Status | When |
|---|---|
| 400 | Invalid FEN, unknown `level`, or no legal moves (game already over) |
| 422 | Malformed request body (FastAPI does this automatically) |
| 500 | A model or Stockfish crashed. The frontend shows "Something went wrong, try again". |

---

## 4. How a turn works

```mermaid
sequenceDiagram
  autonumber
  participant UI as React (chess.js)
  participant API as FastAPI

  Note over UI: Your turn begins
  UI->>API: POST /predict {fen}
  API-->>UI: every model's move probabilities
  Note over UI: Saved in memory, hidden. The board unlocks.
  Note over UI: You play Bg3
  UI->>UI: look up Bg3 in each model's list → rank, prob, hit/miss
  Note over UI: Reveal: dashed arrows, result pill, strip tile
  UI->>API: POST /bot-move {fen after Bg3, level}
  API-->>UI: O-O
  Note over UI: Apply the bot's move, then back to step 1
```

- **The prediction always comes from the position before your move**, because it's fetched when your turn starts. The board stays locked for the split second until it arrives, so you can't move before the model has predicted.
- **Playing Black:** the first call is `/bot-move` on the starting position.
- **Game over:** after every move, chess.js reports checkmate, stalemate, threefold repetition, the 50-move rule or insufficient material, and the UI opens the game-over dialog (S3). Resigning is a button in the browser; it never reaches the server.
- **"Show predictions before I move"** (demo toggle) just shows the prediction that's already in memory early.

---

## 5. What the browser keeps in memory

Everything the review screen needs comes from one array built up during the game:

```ts
type MovePrediction = { uci: string; san: string; prob: number };

type Turn = {
  moveNumber: number;
  fenBefore: string;                               // position the model predicted from
  played: { uci: string; san: string };
  by: "user" | "bot";
  predictions?: Record<string, MovePrediction[]>;  // only on your moves; keyed by model id
};

// App state (React useState / useReducer, no extra libraries)
type AppState = {
  view: "play" | "review" | "analysis";
  modelId: string;          // Model dropdown
  topK: 1 | 3 | 5;          // Top-k dropdown
  botLevel: "easy" | "medium" | "hard";
  userColor: "white" | "black";
  turns: Turn[];
};
```

Scoring is a couple of small, pure functions in `src/scoring.ts`, so the dropdowns can recompute everything instantly:

```ts
function scoreMove(list: MovePrediction[], playedUci: string, k: number) {
  const rank = list.findIndex(m => m.uci === playedUci) + 1;   // 1-based
  return { rank, prob: list[rank - 1].prob,
           result: rank === 1 ? "hit" : rank <= k ? "topk" : "miss" };
}

function summarize(turns: Turn[], modelId: string, k: number, skipFirst = 0) {
  const mine = turns.filter(t => t.by === "user").slice(skipFirst);
  const scored = mine.map(t => scoreMove(t.predictions![modelId], t.played.uci, k));
  return { moves: scored.length,
           top1: scored.filter(s => s.rank === 1).length,
           topk: scored.filter(s => s.rank <= k).length };
}
```

- **Prediction strip (S2/S4):** `scoreMove` for each of your turns gives each tile its color.
- **Game-over and review tables (S3/S4):** `summarize` once per model.
- **"Excluding opening":** `summarize(turns, modelId, k, 8)`, which skips your first 8 moves.

**Promotions:** the model's encoding treats every promotion as a queen promotion, so if you underpromote, match the prediction on the first four characters of the UCI string (`e7e8`).

---

## 6. Bot levels

Stockfish's built-in `UCI_Elo` setting only goes down to 1320, so the weaker levels combine a low `Skill Level` and a shallow search with a chance of playing a **random legal move**. That's simple, and it plays like a beginner (sometimes sensible, sometimes careless).

`app/backend/bot.py`:

```python
LEVELS = {  # placeholders: calibrate by playing 2–3 games against each
    "easy":   {"skill": 0, "depth": 1, "random_rate": 0.50},   # ~400
    "medium": {"skill": 0, "depth": 2, "random_rate": 0.20},   # ~800
    "hard":   {"skill": 3, "depth": 5, "random_rate": 0.05},   # ~1200
}

def bot_move(board: chess.Board, level: str) -> chess.Move:
    cfg = LEVELS[level]
    if random.random() < cfg["random_rate"]:
        return random.choice(list(board.legal_moves))
    engine.configure({"Skill Level": cfg["skill"]})
    return engine.play(board, chess.engine.Limit(depth=cfg["depth"])).move
```

Start one Stockfish process when the app starts (`chess.engine.SimpleEngine.popen_uci("stockfish")`) and close it on shutdown. One user at a time means no locking or pooling is needed.

---

## 7. Loading the models

The model list is a plain Python list in `app/backend/config.py`. Adding a model means adding one line:

```python
MODELS = [
    {"id": "resnet_personal", "name": "ResNet 6×64 · personalized", "kind": "chesspred",
     "path": "models/resnet_personal.pt", "description": "Fine-tuned on whopizza1 · val top-1 51.5%"},
    {"id": "resnet_generic",  "name": "ResNet 6×64 · generic",      "kind": "chesspred",
     "path": "models/resnet_generic.pt",  "description": "Lichess 900–1400 · val top-1 48.3%"},
    {"id": "maia2_rapid",     "name": "Maia-2 (rapid)",             "kind": "maia2",
     "path": "models/maia2",              "description": "Pretrained, off the shelf"},
]
DEFAULT_ELO = 1000   # Maia-2 needs Elo for both players; there's no Elo setting in the UI
```

All models are loaded once at start-up. `app/backend/predictors.py` has one function per kind, each returning `[(move, prob), ...]` for every legal move:

```python
def predict_chesspred(model, board):   # wraps chesspred.models; see below
    ...
def predict_maia2(model, prepared, board):
    move_probs, _ = inference.inference_each(model, prepared, board.fen(), DEFAULT_ELO, DEFAULT_ELO)
    ...                                 # already {uci: prob}, as in notebooks/maia2_intro.ipynb
```

The `/predict` route loops over the models, turns each result into `{uci, san, prob}`, sorts it and returns the lot.

**One small change in `src/chesspred/models/__init__.py`:** today `predict()` returns only the top-k as `(SAN, prob)`. Add a `predict_all(model, fen)` that returns `(uci, san, prob)` for every legal move, using the same masked softmax. Keep `predict()` as it is so the notebooks still work.

**Before you start:** the fine-tuned checkpoints are on the training PC. Copy `models/runs/resnet_6x64_finetune_whopizza1/best.pt` → `models/resnet_personal.pt` and `models/runs/resnet_6x64_lichess/best.pt` → `models/resnet_generic.pt` into this repo.

**Speed:** call `torch.set_num_threads(4)` and use `torch.inference_mode()`. The 6×64 ResNet should take a few milliseconds per position on a CPU. Maia-2 is bigger, so measure it. If the three models together feel slow, the simple fix is to drop Maia-2 from the list.

---

## 8. Files

```
app/backend/
├── main.py         # FastAPI app: the 4 routes, start-up (load models, start Stockfish), serves frontend/dist
├── config.py       # MODELS, LEVELS, TOP_K_OPTIONS, defaults
├── predictors.py   # predict_chesspred, predict_maia2
└── bot.py          # Stockfish + random-move levels

app/frontend/src/
├── api.ts                    # getConfig(), predict(fen), botMove(fen, level)
├── scoring.ts                # scoreMove(), summarize()
├── App.tsx                   # AppState, top bar, switches between views (no router)
├── views/
│   ├── PlayView.tsx          # S2
│   ├── ReviewView.tsx        # S4
│   └── AnalysisView.tsx      # S5
└── components/
    ├── Board.tsx             # react-chessboard + uniform arrows
    ├── PredictionStrip.tsx   # S2 / S4 tiles
    ├── ProbabilityList.tsx   # S4 / S5 bars
    ├── NewGameDialog.tsx     # S1
    └── GameOverDialog.tsx    # S3
```

**Development:** run `uvicorn app.backend.main:app --reload` and `npm run dev` (Vite) side by side, with Vite proxying `/api` to `localhost:8000`.
**Docker:** the multi-stage Dockerfile from the roadmap is unchanged. The existing `docker-compose.yml` already mounts `models/`, and no data volume is needed since nothing is saved.

---

## 9. Tests (keep it to a few)

| Test | Checks |
|---|---|
| `tests/test_api.py::test_predict` | Every model returns every legal move, the probabilities add up to about 1, and the list is sorted. Run on one White-to-move and one Black-to-move position. |
| `test_api.py::test_bot_move` | Each level returns a legal move. |
| `test_api.py::test_bad_fen` | An invalid FEN gives a 400 error. |
| By hand | Play one full game on each level in the browser. |

---

## 10. Build order (roadmap weeks 4–5)

| When | Step |
|---|---|
| Wed Nov 25 | Copy checkpoints, add `predict_all()`, write `predictors.py`. A script prints all three models' top moves for a FEN. |
| Thu–Sun Nov 26–29 *(Thanksgiving, light)* | `main.py` with `/config`, `/predict`, `/bot-move`, plus the tests. Curl works inside Docker. |
| Mon–Tue Nov 30–Dec 1 | Calibrate Easy, Medium and Hard by playing against them. |
| Wed–Fri Dec 2–4 | Frontend: board, New game dialog, Play view, prediction strip, dropdowns. |
| Sat–Mon Dec 5–7 | Game-over dialog, Review, Analysis, frontend build in the Dockerfile. |
| Tue Dec 8 | Fixes, then **feature freeze**. |

---

## 11. Differences from the roadmap

The roadmap (v0.4) still describes the earlier design. Update it when these are confirmed:

- **Endpoints:** `/game/{id}/log` and `/game/{id}/summary` are gone, since nothing is saved and the review is calculated in the browser. `/predict` now returns all models and all legal moves.
- **Bot:** the default is Medium ~800 with three fixed levels, instead of a calibrated ~1000 default.
- **Week 5 / week 6:** "Play 10+ games yourself and save them" as a final test set no longer happens automatically. If you still want that for the report, the simplest option is a "Copy PGN" button on the game-over dialog (chess.js already produces the PGN), saved by hand.

---

## 12. Open questions

1. **Maia-2 in the app?** It's in the model list above as a comparison model, which means the `maia2` package goes into the Docker image. Leaving it out makes the image and start-up lighter.
2. **Opening cut-off** for the "excluding opening" figure: is your first 8 moves fine?
3. **Takeback button** in Play? With everything in browser memory, it's just "remove the last two turns", so it's cheap if you want it.
