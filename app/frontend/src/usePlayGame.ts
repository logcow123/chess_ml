import { useReducer, useRef } from "react";
import { Chess } from "chess.js";
import * as api from "./api";
import { applyUci, gameResult, moveNumberOf, START_FEN, type GameResult } from "./chessUtils";
import type { Color, Predictions, Turn } from "./types";
import type { ColorChoice } from "./components/NewGameDialog";

const BOT_MIN_MS = 650; // so the bot doesn't reply instantly

export type Phase = "predicting" | "your-turn" | "bot-thinking" | "over";

export type PlayGame = {
  id: number;
  fen: string;
  userColor: Color;
  botLevel: string;
  orientation: Color;
  turns: Turn[];
  pending: Predictions | null; // prediction for the current position (your turn), hidden by default
  phase: Phase;
  lastMove: [string, string] | null;
  result: GameResult | null;
  error: { message: string; retry: () => void } | null;
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The current game lives here, in browser memory only (docs/api-plan.md §5). */
export function usePlayGame() {
  const ref = useRef<PlayGame | null>(null);
  const counter = useRef(0);
  const [, rerender] = useReducer((x: number) => x + 1, 0);

  const set = (fn: (g: PlayGame) => PlayGame) => {
    if (ref.current) { ref.current = fn(ref.current); rerender(); }
  };
  const alive = (id: number) => ref.current?.id === id;

  async function predictStep(id: number) {
    const fen = ref.current!.fen;
    set((g) => ({ ...g, phase: "predicting", pending: null, error: null }));
    try {
      const res = await api.predict(fen);
      if (!alive(id)) return;
      set((g) => ({ ...g, pending: res.predictions, phase: "your-turn" }));
    } catch (e) {
      if (!alive(id)) return;
      set((g) => ({ ...g, error: { message: errMsg(e), retry: () => predictStep(id) } }));
    }
  }

  async function botStep(id: number) {
    const { fen, botLevel, userColor } = ref.current!;
    set((g) => ({ ...g, phase: "bot-thinking", error: null }));
    try {
      const [mv] = await Promise.all([api.botMove(fen, botLevel), sleep(BOT_MIN_MS)]);
      if (!alive(id)) return;
      const applied = applyUci(fen, mv.uci);
      if (!applied) throw new Error(`The bot played an illegal move (${mv.uci})`);
      const turn: Turn = { moveNumber: moveNumberOf(fen), fenBefore: fen, by: "bot",
        played: { uci: mv.uci, san: applied.move.san } };
      const result = gameResult(applied.chess, userColor);
      set((g) => ({
        ...g, fen: applied.chess.fen(), turns: [...g.turns, turn],
        lastMove: [applied.move.from, applied.move.to], result, phase: result ? "over" : "predicting",
      }));
      if (!result) await predictStep(id);
    } catch (e) {
      if (!alive(id)) return;
      set((g) => ({ ...g, error: { message: errMsg(e), retry: () => botStep(id) } }));
    }
  }

  function start(level: string, choice: ColorChoice) {
    const id = ++counter.current;
    const userColor: Color = choice === "random" ? (Math.random() < 0.5 ? "white" : "black") : choice;
    ref.current = {
      id, fen: START_FEN, userColor, botLevel: level, orientation: userColor, turns: [], pending: null,
      phase: userColor === "white" ? "predicting" : "bot-thinking", lastMove: null,
      result: null, error: null,
    };
    rerender();
    if (userColor === "white") void predictStep(id);
    else void botStep(id);
  }

  function userMove(from: string, to: string, promotion?: string): boolean {
    const g = ref.current;
    if (!g || g.phase !== "your-turn") return false;
    const chess = new Chess(g.fen);
    let move;
    try {
      move = chess.move({ from, to, promotion });
    } catch {
      return false;
    }
    const uci = move.from + move.to + (move.promotion ?? "");
    const predictions = g.pending ?? {};
    const turn: Turn = { moveNumber: moveNumberOf(g.fen), fenBefore: g.fen, by: "user",
      played: { uci, san: move.san }, predictions };
    const result = gameResult(chess, g.userColor);
    set((s) => ({
      ...s, fen: chess.fen(), turns: [...s.turns, turn], pending: null,
      lastMove: [move.from, move.to], result,
      phase: result ? "over" : "bot-thinking",
    }));
    if (!result) void botStep(g.id);
    return true;
  }

  function resign() {
    // a new id makes any request still in flight ignore its answer
    set((g) => ({ ...g, id: ++counter.current, phase: "over", error: null,
      result: { outcome: "loss", reason: "resigned" } }));
  }

  const flip = () => set((g) => ({ ...g, orientation: g.orientation === "white" ? "black" : "white" }));

  return { game: ref.current, start, userMove, resign, flip };
}
