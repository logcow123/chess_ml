import { fmtProb, scoreMove } from "../scoring";
import type { Turn } from "../types";

type Props = {
  turns: Turn[];          // your moves only
  modelId: string | null;
  topK: number;
  current?: number;       // index of the selected tile (review)
  pendingNumber?: number; // move number of the hidden, ready prediction (play)
  onSelect?: (index: number) => void;
};

export default function PredictionStrip({ turns, modelId, topK, current, pendingNumber, onSelect }: Props) {
  return (
    <div className="strip">
      {turns.map((t, i) => {
        const list = modelId ? t.predictions?.[modelId] : undefined;
        const s = list ? scoreMove(list, t.played.uci, topK) : null;
        const cls = s ? s.result : "none";
        return (
          <span key={i} className={`tile ${cls} ${i === current ? "cur" : ""} ${onSelect ? "click" : ""}`}
            onClick={() => onSelect?.(i)}>
            {t.moveNumber}
            {list && (
              <span className="pop">
                <b>{t.moveNumber}. {t.played.san}</b>
                <span className="muted"> · rank {s!.rank}</span>
                {list.slice(0, topK).map((m, r) => (
                  <span key={m.uci} className={`pop-row ${m.uci.slice(0, 4) === t.played.uci.slice(0, 4) ? "you" : ""}`}>
                    <span className="mono">{r + 1}. {m.san}</span><span className="mono">{fmtProb(m.prob)}</span>
                  </span>
                ))}
              </span>
            )}
          </span>
        );
      })}
      {pendingNumber !== undefined && <span className="tile pend">{pendingNumber}</span>}
    </div>
  );
}
