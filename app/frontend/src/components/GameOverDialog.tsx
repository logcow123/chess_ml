import { useState } from "react";
import { capital, type GameResult } from "../chessUtils";
import type { Color, ModelInfo, Turn } from "../types";
import ModelTable from "./ModelTable";

type Props = {
  result: GameResult;
  turns: Turn[];
  userColor: Color;
  botLabel: string;
  models: ModelInfo[];
  modelId: string | null;
  topK: number;
  onModel: (id: string) => void;
  onReview: () => void;
  onNewGame: () => void;
  onCopyPgn: () => Promise<boolean>;
  onClose: () => void;
};

const TITLES: Record<GameResult["outcome"], [string, string]> = {
  win: ["🏆", "You won"],
  loss: ["🏳️", "You lost"],
  draw: ["🤝", "Draw"],
};

export default function GameOverDialog(p: Props) {
  const [copied, setCopied] = useState<string | null>(null);
  const [icon, title] = TITLES[p.result.outcome];
  const reason = p.result.reason === "resigned" ? "you resigned" : p.result.reason;
  const yourMoves = p.turns.filter((t) => t.by === "user").length;
  return (
    <div className="dim">
      <div className="modal">
        <button className="modal-x" onClick={p.onClose} title="Look at the final board">×</button>
        <div className="row">
          <span style={{ fontSize: 28 }}>{icon}</span>
          <div>
            <div className="modal-title" style={{ margin: 0 }}>{title} · {reason}</div>
            <div className="muted">{yourMoves} moves · vs {p.botLabel} · {capital(p.userColor)}</div>
          </div>
        </div>
        <div className="lbl" style={{ margin: "18px 0 6px" }}>How well each model predicted you</div>
        <ModelTable models={p.models} turns={p.turns} modelId={p.modelId} topK={p.topK} onModel={p.onModel} />
        <div className="row" style={{ marginTop: 20 }}>
          <button className="btn primary" onClick={p.onReview} disabled={yourMoves === 0}>Review game ▸</button>
          <button className="btn" onClick={p.onNewGame}>New game</button>
          <span className="spacer" />
          <button className="btn sm ghost" onClick={async () => setCopied((await p.onCopyPgn()) ? "Copied" : "Copy failed")}>
            {copied ?? "Copy PGN"}
          </button>
        </div>
      </div>
    </div>
  );
}
