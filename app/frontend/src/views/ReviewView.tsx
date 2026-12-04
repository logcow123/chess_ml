import { useEffect } from "react";
import Board from "../components/Board";
import ModelTable from "../components/ModelTable";
import PredictionStrip from "../components/PredictionStrip";
import ProbabilityList from "../components/ProbabilityList";
import { moveLabel } from "../chessUtils";
import { pct, predictionArrows, resultLabel, scoreMove, summarize } from "../scoring";
import type { AppConfig, Color, Turn } from "../types";

const OPENING_MOVES = 8; // "excluding your first 8 moves"

type Props = {
  config: AppConfig;
  turns: Turn[];
  userColor: Color;
  modelId: string | null;
  topK: number;
  index: number;
  onIndex: (i: number) => void;
  onModel: (id: string) => void;
  onNewGame: () => void;
  boardSize: number;
};

export default function ReviewView({ config, turns, userColor, modelId, topK, index, onIndex, onModel, onNewGame, boardSize }: Props) {
  const mine = turns.map((t, i) => ({ t, i })).filter(({ t }) => t.by === "user");
  const n = mine.length;
  const sel = mine[Math.min(index, n - 1)];

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if (e.key === "ArrowLeft") onIndex(Math.max(0, index - 1));
      else if (e.key === "ArrowRight") onIndex(Math.min(n - 1, index + 1));
      else if (e.key === "Home") onIndex(0);
      else if (e.key === "End") onIndex(n - 1);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [index, n, onIndex]);

  if (!sel) return <div className="empty">No moves to review yet. Play a game first.</div>;

  const turn = sel.t;
  const prev = turns[sel.i - 1];
  const list = modelId ? turn.predictions?.[modelId] : undefined;
  const score = list ? scoreMove(list, turn.played.uci, topK) : null;
  const arrows = predictionArrows(list, topK, "pred", turn.played.uci);
  const rest = modelId ? summarize(turns, modelId, topK, OPENING_MOVES) : null;

  return (
    <div className="two-col">
      <div style={{ width: boardSize }}>
        <Board fen={turn.fenBefore} orientation={userColor} size={boardSize} arrows={arrows}
          lastMove={prev ? [prev.played.uci.slice(0, 2), prev.played.uci.slice(2, 4)] : null} />
        <div className="row center" style={{ marginTop: 10 }}>
          <button className="btn sm" onClick={() => onIndex(0)} disabled={index === 0}>⏮</button>
          <button className="btn sm" onClick={() => onIndex(index - 1)} disabled={index === 0}>◀</button>
          <span className="mono step-label">{moveLabel(turn)}</span>
          <button className="btn sm" onClick={() => onIndex(index + 1)} disabled={index >= n - 1}>▶</button>
          <button className="btn sm" onClick={() => onIndex(n - 1)} disabled={index >= n - 1}>⏭</button>
        </div>
        <div className="card" style={{ marginTop: 10 }}>
          <div className="row"><h5>Your moves · click to jump</h5></div>
          <PredictionStrip turns={mine.map((m) => m.t)} modelId={modelId} topK={topK} current={index} onSelect={onIndex} />
        </div>
      </div>

      <div className="col side">
        <div className="card">
          <div className="row">
            <h5 className="move-title">{moveLabel(turn)}</h5><span className="spacer" />
            {score && <span className={`pill ${score.result}`}>{resultLabel(score, topK)}</span>}
          </div>
          {list ? <ProbabilityList list={list} k={topK} playedUci={turn.played.uci} />
                : <div className="muted small">No prediction from this model for this move.</div>}
        </div>
        <div className="card">
          <div className="row"><h5>This game</h5></div>
          <ModelTable models={config.models} turns={turns} modelId={modelId} topK={topK} onModel={onModel} />
          {rest && (
            <div className="muted small" style={{ marginTop: 6 }}>
              Excluding your first {OPENING_MOVES} moves: {rest.moves ? `${pct(rest.top1, rest.moves)} top-1` : "not enough moves yet"}
            </div>
          )}
        </div>
        <div className="row"><button className="btn" onClick={onNewGame}>＋ New game</button></div>
      </div>
    </div>
  );
}
