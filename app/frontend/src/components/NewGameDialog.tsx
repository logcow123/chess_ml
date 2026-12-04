import { useState } from "react";
import type { BotLevel } from "../types";

export type ColorChoice = "white" | "black" | "random";

type Props = {
  levels: BotLevel[];
  defaultLevel: string;
  onStart: (level: string, color: ColorChoice) => void;
  onCancel?: () => void;
};

export default function NewGameDialog({ levels, defaultLevel, onStart, onCancel }: Props) {
  const [level, setLevel] = useState(defaultLevel);
  const [color, setColor] = useState<ColorChoice>("white");
  return (
    <div className="dim">
      <div className="modal">
        <div className="modal-title">New game</div>
        <div className="lbl">Bot difficulty</div>
        <div className="diff-grid">
          {levels.map((l) => (
            <button key={l.id} className={`diff ${l.id === level ? "on" : ""}`} onClick={() => setLevel(l.id)}>
              <b>{l.name}</b><span className="muted">~{l.approx_elo}</span>
            </button>
          ))}
        </div>
        <div className="lbl">You play as</div>
        <div className="seg">
          {([["white", "♔ White"], ["black", "♚ Black"], ["random", "🎲 Random"]] as const).map(([v, label]) => (
            <button key={v} className={color === v ? "on" : ""} onClick={() => setColor(v)}>{label}</button>
          ))}
        </div>
        <div className="row" style={{ marginTop: 24 }}>
          <button className="btn primary big-btn" onClick={() => onStart(level, color)}>Start game ▸</button>
          <span className="spacer" />
          {onCancel && <button className="btn ghost" onClick={onCancel}>Cancel</button>}
        </div>
      </div>
    </div>
  );
}
