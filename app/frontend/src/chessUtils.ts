import { Chess } from "chess.js";
import type { Color, Turn } from "./types";

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export type GameResult = { outcome: "win" | "loss" | "draw"; reason: string };

export const moveNumberOf = (fen: string) => Number(fen.split(" ")[5] ?? 1);
export const sideToMove = (fen: string): Color => (fen.split(" ")[1] === "b" ? "black" : "white");
export const capital = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** "7. Bg3" for White, "7… Bc5" for Black. */
export const moveLabel = (t: Pick<Turn, "moveNumber" | "fenBefore" | "played">) =>
  `${t.moveNumber}${sideToMove(t.fenBefore) === "white" ? "." : "…"} ${t.played.san}`;

/** The game result after a move, from the user's point of view, or null if the game goes on. */
export function gameResult(chess: Chess, userColor: Color): GameResult | null {
  if (chess.isCheckmate()) {
    const loser: Color = chess.turn() === "w" ? "white" : "black";
    return { outcome: loser === userColor ? "loss" : "win", reason: "checkmate" };
  }
  if (chess.isStalemate()) return { outcome: "draw", reason: "stalemate" };
  if (chess.isInsufficientMaterial()) return { outcome: "draw", reason: "insufficient material" };
  if (chess.isThreefoldRepetition()) return { outcome: "draw", reason: "threefold repetition" };
  if (chess.isDrawByFiftyMoves()) return { outcome: "draw", reason: "50-move rule" };
  if (chess.isDraw()) return { outcome: "draw", reason: "draw" };
  return null;
}

/** Apply a UCI move ("e7e8q") to a FEN; returns the new chess.js instance and the move, or null if illegal. */
export function applyUci(fen: string, uci: string) {
  const chess = new Chess(fen);
  try {
    const move = chess.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
    return { chess, move };
  } catch {
    return null;
  }
}

export function buildPgn(turns: Turn[], userColor: Color, botName: string, result: GameResult | null) {
  const chess = new Chess();
  for (const t of turns) chess.move(t.played.san);
  chess.setHeader("Event", "Move Predictor game");
  chess.setHeader("Date", new Date().toISOString().slice(0, 10).replace(/-/g, "."));
  chess.setHeader("White", userColor === "white" ? "You" : botName);
  chess.setHeader("Black", userColor === "black" ? "You" : botName);
  if (result) {
    const userWon = result.outcome === "win", draw = result.outcome === "draw";
    const whiteWon = (userColor === "white") === userWon;
    chess.setHeader("Result", draw ? "1/2-1/2" : whiteWon ? "1-0" : "0-1");
    chess.setHeader("Termination", result.reason);
  }
  return chess.pgn();
}

export async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  }
}
