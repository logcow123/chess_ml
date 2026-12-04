export type Color = "white" | "black";

export type MovePrediction = { uci: string; san: string; prob: number };
/** Every model's predictions for one position, keyed by model id, sorted most likely first. */
export type Predictions = Record<string, MovePrediction[]>;

export type ModelInfo = { id: string; name: string; description: string; tag?: string | null };
export type BotLevel = { id: string; name: string; approx_elo: number };

export type AppConfig = {
  models: ModelInfo[];
  default_model: string | null;
  top_k_options: number[];
  default_top_k: number;
  bot_levels: BotLevel[];
  default_bot_level: string;
};

export type Turn = {
  moveNumber: number;
  fenBefore: string; // position the models predicted from
  played: { uci: string; san: string };
  by: "user" | "bot";
  predictions?: Predictions; // only on your moves
};

export type ArrowKind = "pred" | "predDash" | "played";
export type ArrowSpec = { from: string; to: string; kind: ArrowKind; label?: string };
