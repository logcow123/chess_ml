"""App settings: the model list, bot levels and UI defaults.

Adding a model means adding one entry to MODELS. A model whose file isn't in
models/ yet is skipped at start-up (with a log line), so the app runs with
whatever is there. Maia-2 downloads its own weights into models/maia2/ the
first time the container starts.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root (/app in Docker)
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
FRONTEND_DIST = Path(os.environ.get("FRONTEND_DIST", ROOT / "app" / "frontend" / "dist"))

# kind = "chesspred": your own model (see predictors.ChessPredPredictor for the formats it loads)
# kind = "maia2":     the pretrained Maia-2 package
MODELS = [
    {"id": "resnet_personal", "name": "ResNet 6×64 · personalized", "kind": "chesspred",
     "path": "resnet_personal.pt", "description": "Fine-tuned on whopizza1"},
    {"id": "resnet_generic", "name": "ResNet 6×64 · generic", "kind": "chesspred",
     "path": "resnet_generic.pt", "description": "Lichess 900–1400"},
    {"id": "maia2_rapid", "name": "Maia-2 (rapid)", "kind": "maia2", "maia_type": "rapid",
     "path": "maia2", "description": "Pretrained, off the shelf", "tag": "comparison"},
]

# The first of these that loaded becomes the default in the Model dropdown.
DEFAULT_MODEL_ORDER = ["resnet_personal", "resnet_generic", "maia2_rapid"]

DEFAULT_ELO = int(os.environ.get("DEFAULT_ELO", 1000))   # Maia-2 needs an Elo for both players

TOP_K_OPTIONS = [1, 3, 5]
DEFAULT_TOP_K = 3

BOT_LEVELS = [
    {"id": "easy", "name": "Easy", "approx_elo": 400},
    {"id": "medium", "name": "Medium", "approx_elo": 800},
    {"id": "hard", "name": "Hard", "approx_elo": 1200},
]
DEFAULT_BOT_LEVEL = "medium"

TORCH_THREADS = int(os.environ.get("TORCH_THREADS", 4))
