import { useMemo, useState } from "react";
import { Chess, type Square } from "chess.js";
import { Chessboard, defaultPieces } from "react-chessboard";
import type { ArrowSpec, Color } from "../types";

const BLUE = "#2f6fde";
const GREEN = "#2e9e5b";
const W = 0.18; // every arrow has the same width; only color, dash and the rank label differ

type Props = {
  fen: string;
  orientation: Color;
  size: number;
  arrows?: ArrowSpec[];
  lastMove?: [string, string] | null;
  /** Which side's pieces the user may move: "white", "black", "both", or none. */
  movable?: Color | "both" | null;
  onMove?: (from: string, to: string, promotion?: string) => boolean;
};

function sqXY(sq: string, flip: boolean): [number, number] {
  const f = sq.charCodeAt(0) - 97, r = Number(sq[1]) - 1;
  return flip ? [7 - f + 0.5, r + 0.5] : [f + 0.5, 7 - r + 0.5];
}

/** Put each rank label part-way along its arrow, sliding it along when it would cover another label. */
function placeLabels(arrows: ArrowSpec[], flip: boolean): ([number, number] | null)[] {
  const placed: [number, number][] = [];
  return arrows.map((a) => {
    if (!a.label) return null;
    const [x1, y1] = sqXY(a.from, flip), [x2, y2] = sqXY(a.to, flip);
    const L = Math.hypot(x2 - x1, y2 - y1);
    const candidates = [0.42, 0.62, 0.25, 0.8].map((t) => [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t] as [number, number])
      .concat(L > 1.5 ? [] : [[x1 + (x2 - x1) * 0.42 + 0.22, y1 + (y2 - y1) * 0.42 - 0.22]]);
    const pos = candidates.find(([x, y]) => placed.every(([px, py]) => Math.hypot(px - x, py - y) > 0.44)) ?? candidates[0];
    placed.push(pos);
    return pos;
  });
}

function ArrowLayer({ arrows, flip }: { arrows: ArrowSpec[]; flip: boolean }) {
  const labels = placeLabels(arrows, flip);
  return (
    <svg className="arrow-layer" viewBox="0 0 8 8" aria-hidden>
      <defs>
        {([["b", BLUE], ["g", GREEN]] as const).map(([k, c]) => (
          <marker key={k} id={`ah-${k}`} viewBox="0 0 10 10" refX="5" refY="5" markerWidth="2.6"
            markerHeight="2.6" orient="auto-start-reverse" markerUnits="strokeWidth">
            <path d="M0,0 L10,5 L0,10 z" fill={c} />
          </marker>
        ))}
      </defs>
      {arrows.map((a, i) => {
        const played = a.kind === "played";
        const dashed = a.kind === "predDash";
        const [x1, y1] = sqXY(a.from, flip), [x2, y2] = sqXY(a.to, flip);
        const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy), sh = W * 2.6 * 0.55;
        return (
          <line key={`l${a.from}${a.to}${a.kind}${i}`} x1={x1} y1={y1} x2={x2 - (dx / L) * sh} y2={y2 - (dy / L) * sh}
            stroke={played ? GREEN : BLUE} strokeWidth={W} strokeLinecap={dashed ? "butt" : "round"} opacity={0.85}
            strokeDasharray={dashed ? ".2 .13" : undefined} markerEnd={`url(#ah-${played ? "g" : "b"})`} />
        );
      })}
      {arrows.map((a, i) => {
        const pos = labels[i];
        if (!a.label || !pos) return null;
        const [lx, ly] = pos, wide = a.label.length > 1;
        return (
          <g key={`t${a.from}${a.to}${a.kind}${i}`}>
            <circle cx={lx} cy={ly} r={wide ? 0.24 : 0.2} fill={a.kind === "played" ? GREEN : BLUE} stroke="#fff" strokeWidth={0.04} />
            <text x={lx} y={ly + 0.085} textAnchor="middle" fontSize={wide ? 0.21 : 0.24}
              fontWeight={700} fill="#fff" fontFamily="system-ui, sans-serif">{a.label}</text>
          </g>
        );
      })}
    </svg>
  );
}

export default function Board({ fen, orientation, size, arrows = [], lastMove, movable = null, onMove }: Props) {
  const [selected, setSelected] = useState<string | null>(null);
  const [promotion, setPromotion] = useState<{ from: string; to: string } | null>(null);
  const chess = useMemo(() => new Chess(fen), [fen]);
  const turn: Color = chess.turn() === "w" ? "white" : "black";
  const canMove = !!onMove && (movable === "both" || movable === turn);

  // forget a selection when the position changes
  const [seenFen, setSeenFen] = useState(fen);
  if (seenFen !== fen) {
    setSeenFen(fen);
    setSelected(null);
    setPromotion(null);
  }

  const targets = useMemo(() => {
    if (!selected || !canMove) return [];
    return chess.moves({ square: selected as Square, verbose: true }).map((m) => m.to as string);
  }, [selected, canMove, chess]);

  const isOwnPiece = (sq: string) => {
    const p = chess.get(sq as Square);
    return !!p && p.color === chess.turn();
  };

  function tryMove(from: string, to: string): boolean {
    if (!canMove || !onMove) return false;
    const legal = chess.moves({ square: from as Square, verbose: true }).filter((m) => m.to === to);
    if (legal.length === 0) return false;
    if (legal.some((m) => m.promotion)) {
      setPromotion({ from, to });
      setSelected(null);
      return false;
    }
    setSelected(null);
    return onMove(from, to);
  }

  function onSquareClick({ square }: { square: string }) {
    if (!canMove) return;
    if (selected && targets.includes(square)) {
      tryMove(selected, square);
      return;
    }
    setSelected(isOwnPiece(square) && square !== selected ? square : null);
  }

  const squareStyles: Record<string, React.CSSProperties> = {};
  if (lastMove) for (const sq of lastMove) squareStyles[sq] = { boxShadow: "inset 0 0 0 999px rgba(232,214,90,.45)" };
  if (chess.inCheck()) {
    const king = chess.findPiece({ type: "k", color: chess.turn() })[0];
    if (king) squareStyles[king] = { ...squareStyles[king], background: "radial-gradient(circle, rgba(214,69,69,.85) 0%, rgba(214,69,69,.35) 45%, transparent 72%)" };
  }
  if (selected) squareStyles[selected] = { ...squareStyles[selected], boxShadow: "inset 0 0 0 999px rgba(47,111,222,.28)" };
  for (const t of targets) {
    const capture = !!chess.get(t as Square);
    squareStyles[t] = {
      ...squareStyles[t],
      backgroundImage: capture
        ? "radial-gradient(circle, transparent 58%, rgba(30,30,30,.28) 60%)"
        : "radial-gradient(circle, rgba(30,30,30,.25) 17%, transparent 19%)",
      cursor: "pointer",
    };
  }

  const promoColor = turn === "white" ? "w" : "b";

  return (
    <div className="board-wrap" style={{ width: size, height: size }}>
      <Chessboard
        options={{
          id: "main",
          position: fen,
          boardOrientation: orientation,
          allowDragging: canMove,
          allowDrawingArrows: false,
          animationDurationInMs: 180,
          squareStyles,
          lightSquareStyle: { backgroundColor: "#ecebe6" },
          darkSquareStyle: { backgroundColor: "#b5b1a6" },
          boardStyle: { borderRadius: 4, boxShadow: "0 0 0 2px #4a4a4a" },
          alphaNotationStyle: { fontSize: 10, fontWeight: 600, position: "absolute", bottom: 1, right: 3, userSelect: "none" },
          numericNotationStyle: { fontSize: 10, fontWeight: 600, position: "absolute", top: 1, left: 3, userSelect: "none" },
          darkSquareNotationStyle: { color: "#ecebe6" },
          lightSquareNotationStyle: { color: "#8f8a7e" },
          canDragPiece: ({ square }) => canMove && !!square && isOwnPiece(square),
          onPieceDrop: ({ sourceSquare, targetSquare }) =>
            !!targetSquare && sourceSquare !== targetSquare && tryMove(sourceSquare, targetSquare),
          onSquareClick,
        }}
      />
      <ArrowLayer arrows={arrows} flip={orientation === "black"} />
      {promotion && (
        <div className="promo-dim" onClick={() => setPromotion(null)}>
          <div className="promo" onClick={(e) => e.stopPropagation()}>
            <div className="lbl">Promote to</div>
            <div className="promo-row">
              {["q", "r", "b", "n"].map((p) => {
                const Piece = defaultPieces[`${promoColor}${p.toUpperCase()}`];
                return (
                  <button key={p} className="promo-btn" title={p}
                    onClick={() => { const pr = promotion; setPromotion(null); onMove?.(pr.from, pr.to, p); }}>
                    <Piece />
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
