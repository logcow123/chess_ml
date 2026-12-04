import type { ArrowSpec, MovePrediction, Turn } from "./types";

export type MoveResult = "hit" | "topk" | "miss";
export type Score = { rank: number; prob: number; result: MoveResult };

/** 1-based rank of a move in a prediction list. Underpromotions match the queen promotion
 *  that the from→to models predict (first four characters of the UCI string). */
export function rankOf(list: MovePrediction[], uci: string): number {
  let i = list.findIndex((m) => m.uci === uci);
  if (i < 0 && uci.length === 5) i = list.findIndex((m) => m.uci.slice(0, 4) === uci.slice(0, 4));
  return i < 0 ? list.length + 1 : i + 1;
}

export function scoreMove(list: MovePrediction[], playedUci: string, k: number): Score {
  const rank = rankOf(list, playedUci);
  return {
    rank,
    prob: list[rank - 1]?.prob ?? 0,
    result: rank === 1 ? "hit" : rank <= k ? "topk" : "miss",
  };
}

export function summarize(turns: Turn[], modelId: string, k: number, skipFirst = 0) {
  const mine = turns.filter((t) => t.by === "user" && t.predictions?.[modelId]).slice(skipFirst);
  const scored = mine.map((t) => scoreMove(t.predictions![modelId], t.played.uci, k));
  return {
    moves: scored.length,
    top1: scored.filter((s) => s.rank === 1).length,
    topk: scored.filter((s) => s.rank <= k).length,
  };
}

export const pct = (n: number, d: number) => (d === 0 ? "—" : `${Math.round((100 * n) / d)}%`);
export const fmtProb = (p: number) => (p >= 0.995 ? "99%" : p < 0.005 ? "<1%" : `${Math.round(p * 100)}%`);

/** Arrows for "the model's top-k from this position" plus, optionally, the move that was played. */
export function predictionArrows(
  list: MovePrediction[] | undefined, k: number, kind: "pred" | "predDash", playedUci?: string,
): ArrowSpec[] {
  if (!list) return [];
  const playedRank = playedUci ? rankOf(list, playedUci) : 0;
  const arrows: ArrowSpec[] = list.slice(0, k)
    .map((m, i) => ({ m, rank: i + 1 }))
    .filter(({ rank }) => rank !== playedRank)
    .map(({ m, rank }) => ({ from: m.uci.slice(0, 2), to: m.uci.slice(2, 4), kind, label: String(rank) }));
  if (playedUci) {
    arrows.push({ from: playedUci.slice(0, 2), to: playedUci.slice(2, 4), kind: "played",
      label: playedRank <= list.length ? String(playedRank) : undefined });
  }
  return arrows;
}

export function resultLabel(s: Score, k: number) {
  if (s.result === "hit") return "#1 pick";
  if (s.result === "topk") return `in top ${k} · rank ${s.rank}`;
  return `not in top ${k} · rank ${s.rank}`;
}
