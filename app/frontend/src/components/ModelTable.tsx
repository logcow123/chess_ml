import { pct, summarize } from "../scoring";
import type { ModelInfo, Turn } from "../types";

type Props = {
  models: ModelInfo[];
  turns: Turn[];
  modelId: string | null;
  topK: number;
  onModel?: (id: string) => void;
};

/** How well each model predicted your moves this game (wireframes S3 / S4). */
export default function ModelTable({ models, turns, modelId, topK, onModel }: Props) {
  if (models.length === 0) return <div className="muted small">No models loaded.</div>;
  return (
    <table className="mt">
      <thead>
        <tr><th>Model</th><th className="num">Top-1</th>{topK !== 1 && <th className="num">Top-{topK}</th>}</tr>
      </thead>
      <tbody>
        {models.map((m) => {
          const s = summarize(turns, m.id, topK);
          return (
            <tr key={m.id} className={`${m.id === modelId ? "cur" : ""} ${onModel ? "click" : ""}`}
              onClick={() => onModel?.(m.id)}>
              <td>{m.name}</td>
              <td className="num">{pct(s.top1, s.moves)}</td>
              {topK !== 1 && <td className="num">{pct(s.topk, s.moves)}</td>}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
