import { useEffect, useState } from "react";
import { Chess } from "chess.js";
import * as api from "../api";
import Board from "../components/Board";
import ProbabilityList from "../components/ProbabilityList";
import { applyUci, capital, gameResult, sideToMove, START_FEN } from "../chessUtils";
import { fmtProb, predictionArrows } from "../scoring";
import type { AppConfig, Color, Predictions } from "../types";

export type AnalysisState = {
  history: { fen: string; lastMove: [string, string] | null }[];
  orientation: Color;
};
export const initialAnalysis = (): AnalysisState => ({ history: [{ fen: START_FEN, lastMove: null }], orientation: "white" });

type Props = {
  config: AppConfig;
  state: AnalysisState;
  setState: (s: AnalysisState) => void;
  cache: Map<string, Predictions>;
  modelId: string | null;
  topK: number;
  boardSize: number;
};

export default function AnalysisView({ config, state, setState, cache, modelId, topK, boardSize }: Props) {
  const { fen, lastMove } = state.history[state.history.length - 1];
  const [preds, setPreds] = useState<Predictions | null>(cache.get(fen) ?? null);
  const [error, setError] = useState<string | null>(null);
  const [fenInput, setFenInput] = useState("");
  const [fenError, setFenError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);

  const over = gameResult(new Chess(fen), "white");

  useEffect(() => {
    let cancelled = false;
    setError(null);
    if (over) { setPreds(null); return; }
    const hit = cache.get(fen);
    if (hit) { setPreds(hit); return; }
    setPreds(null);
    api.predict(fen)
      .then((r) => { cache.set(fen, r.predictions); if (!cancelled) setPreds(r.predictions); })
      .catch((e) => { if (!cancelled) setError(e instanceof Error ? e.message : String(e)); });
    return () => { cancelled = true; };
  }, [fen, retry]); // eslint-disable-line react-hooks/exhaustive-deps

  const push = (uci: string) => {
    const applied = applyUci(fen, uci);
    if (!applied) return false;
    setState({ ...state, history: [...state.history, { fen: applied.chess.fen(), lastMove: [applied.move.from, applied.move.to] }] });
    return true;
  };

  const loadFen = () => {
    const text = fenInput.trim();
    try {
      const chess = new Chess(text);
      setState({ ...state, history: [{ fen: chess.fen(), lastMove: null }] });
      setFenError(null);
      setFenInput("");
    } catch (e) {
      setFenError(e instanceof Error ? e.message : "Invalid FEN");
    }
  };

  const list = modelId ? preds?.[modelId] : undefined;
  const side = capital(sideToMove(fen));
  const others = config.models.filter((m) => m.id !== modelId);

  return (
    <div className="two-col">
      <div style={{ width: boardSize }}>
        <Board fen={fen} orientation={state.orientation} size={boardSize} lastMove={lastMove}
          arrows={predictionArrows(list, topK, "pred")} movable="both"
          onMove={(from, to, promo) => push(from + to + (promo ?? ""))} />
        <div className="row center" style={{ marginTop: 10 }}>
          <button className="btn sm" disabled={state.history.length < 2}
            onClick={() => setState({ ...state, history: state.history.slice(0, -1) })}>↶ Undo</button>
          <button className="btn sm"
            onClick={() => setState({ ...state, orientation: state.orientation === "white" ? "black" : "white" })}>⇅ Flip</button>
          <button className="btn sm" onClick={() => setState({ ...state, history: [{ fen: START_FEN, lastMove: null }] })}>⟲ Reset</button>
        </div>
      </div>

      <div className="col side">
        <div className="card">
          <div className="row"><h5>Model thinks {side} plays…</h5></div>
          {over ? <div className="muted small">Game over ({over.reason}): no moves to predict.</div>
            : error ? (
              <div className="row"><span className="muted small">Something went wrong, try again ({error}).</span>
                <button className="btn sm" onClick={() => setRetry((r) => r + 1)}>Retry</button></div>
            ) : !modelId ? <div className="muted small">No models loaded.</div>
            : !list ? <div className="muted small">Predicting…</div>
            : <>
                <ProbabilityList list={list} k={topK} onPick={push} />
                <div className="muted small">Click a row to play that move</div>
              </>}
        </div>

        {others.length > 0 && (
          <div className="card">
            <div className="row"><h5>Other models' #1 pick</h5></div>
            <table className="mt">
              <tbody>
                {others.map((m) => {
                  const top = preds?.[m.id]?.[0];
                  return <tr key={m.id}><td>{m.name}</td><td className="num">{top ? `${top.san} · ${fmtProb(top.prob)}` : "—"}</td></tr>;
                })}
              </tbody>
            </table>
          </div>
        )}

        <div className="card">
          <div className="row"><h5>Set up a position</h5></div>
          <div className="row">
            <input className="input grow" placeholder="Paste a FEN…" value={fenInput}
              onChange={(e) => setFenInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && loadFen()} />
            <button className="btn sm" onClick={loadFen} disabled={!fenInput.trim()}>Load</button>
          </div>
          {fenError && <div className="small" style={{ color: "var(--miss)", marginTop: 6 }}>{fenError}</div>}
        </div>
      </div>
    </div>
  );
}
