# Move Predictor app

The playable app from `docs/wireframes.html` (screens S1–S6) and `docs/api-plan.md`: a FastAPI
backend (Stockfish bot + every model's predictions) and a React frontend, in one Docker container.

```
app/
├── backend/            FastAPI: /api/health, /api/config, /api/predict, /api/bot-move (+ serves the built frontend)
│   ├── config.py       model list, bot levels, top-k options, defaults
│   ├── predictors.py   Maia-2 and your own (chesspred) model loaders
│   ├── maia2_config.yaml  Maia-2 architecture config (so nothing is downloaded)
│   ├── bot.py          Stockfish + random-move levels (Easy / Medium / Hard)
│   └── main.py
└── frontend/           Vite + React + TypeScript, react-chessboard + chess.js
    └── src/
        ├── api.ts, scoring.ts, chessUtils.ts, usePlayGame.ts
        ├── views/      PlayView (S2), ReviewView (S4), AnalysisView (S5)
        └── components/ Board, TopBar, Dropdown, PredictionStrip, ProbabilityList,
                        ModelTable, NewGameDialog (S1), GameOverDialog (S3)
```

## Run it

```bash
docker compose up --build          # from the repo root, then open http://localhost:8000
```

Maia-2 loads from `models/maia2/rapid_model.pt`, which you already have. On a fresh clone
(`models/` isn't in git) the first start downloads it there from Google Drive instead, via the
`maia2` package. Watch `docker compose logs -f` for `Ready: 1 model(s) loaded: ['maia2_rapid']`.

Tests (inside the running container):

```bash
docker compose exec app python -m pytest tests/test_api.py -q
```

## Add your own model

1. Copy the checkpoints from the training PC into `models/` with the names `config.py` expects:
   - `models/runs/resnet_6x64_finetune_whopizza1/best.pt` → `models/resnet_personal.pt`
   - `models/runs/resnet_6x64_lichess/best.pt` → `models/resnet_generic.pt`
2. `docker compose restart` (no rebuild needed: `models/` is mounted).

They're loaded with your own package: `chesspred.models.load_model()` rebuilds the model from the
checkpoint's config (SE blocks and Elo conditioning included), and `chesspred.models.predict_all()`
scores every legal move. Elo-conditioned models get `DEFAULT_ELO` for both players.

A model whose file is missing is skipped, so the app works with any subset. The first model in
`DEFAULT_MODEL_ORDER` that loaded becomes the default in the Model dropdown. Edit the
`description` lines in `config.py` to show each model's validation accuracy, and add a line to
`MODELS` for any other checkpoint you want to compare.

## Develop without Docker (in a separate virtual environment)

```bash
pip install -r requirements-app.txt torch==2.8.0 && pip install --no-deps maia2==0.10.0 && pip install -e .
brew install stockfish                              # or set STOCKFISH_PATH
uvicorn app.backend.main:app --reload               # API on :8000
cd app/frontend && npm install && npm run dev       # UI on :5173, proxies /api to :8000
```

## Notes

- **Nothing is saved.** The game lives in browser memory; refreshing starts over. The game-over
  dialog has a **Copy PGN** button if you want to keep a game for the final evaluation.
- **Bot levels** in `bot.py` are the plan's placeholders. Calibrate them by playing 2–3 games at each.
- **Maia-2 Elo:** both players get `DEFAULT_ELO` (1000), set in `docker-compose.yml`.
- **Promotions:** the from→to models predict every promotion as a queen, so an underpromotion is
  scored against the queen promotion (api-plan §5). Maia-2 ranks underpromotions separately.
- **Maia-2 version:** the image uses `maia2==0.10.0`, the newest on PyPI. Its predictions match
  your `maia2_intro.ipynb` output. Two differences from the GitHub version you used: 0.10 wants a
  `config.yaml` next to the weights (the backend ships it as `app/backend/maia2_config.yaml`), and
  its `inference_each` returns one extra 0% move (`a1h8` / `a8h1`), which the backend drops.
