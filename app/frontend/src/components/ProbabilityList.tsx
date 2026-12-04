import { fmtProb, rankOf } from "../scoring";
import type { MovePrediction } from "../types";

type Props = {
  list: MovePrediction[];
  k: number;
  playedUci?: string;
  onPick?: (uci: string) => void;
};

function Row({ m, rank, you, miss, onPick }: {
  m: MovePrediction; rank: number; you?: boolean; miss?: boolean; onPick?: (uci: string) => void;
}) {
  return (
    <div className={`pb ${you ? "you" : ""} ${miss ? "miss" : ""} ${onPick ? "click" : ""}`}
      onClick={() => onPick?.(m.uci)} role={onPick ? "button" : undefined}>
      <span className="rk">{rank}</span>
      <span className="mono">{m.san}{you ? " ✓" : ""}</span>
      <span className="bar"><i style={{ width: `${Math.max(1, m.prob * 100)}%` }} /></span>
      <span className="pct">{fmtProb(m.prob)}</span>
    </div>
  );
}

export default function ProbabilityList({ list, k, playedUci, onPick }: Props) {
  const playedRank = playedUci ? rankOf(list, playedUci) : 0;
  return (
    <div>
      {list.slice(0, k).map((m, i) => (
        <Row key={m.uci} m={m} rank={i + 1} you={i + 1 === playedRank} onPick={onPick} />
      ))}
      {playedUci && playedRank > k && list[playedRank - 1] && (
        <>
          <div className="pb-gap">⋯</div>
          <Row m={list[playedRank - 1]} rank={playedRank} you miss />
        </>
      )}
    </div>
  );
}
