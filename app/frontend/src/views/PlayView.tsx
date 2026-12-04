import { useState } from "react";
import Board from "../components/Board";
import GameOverDialog from "../components/GameOverDialog";
import NewGameDialog, { type ColorChoice } from "../components/NewGameDialog";
import PredictionStrip from "../components/PredictionStrip";
import { buildPgn, capital, copyText, moveLabel, moveNumberOf, START_FEN } from "../chessUtils";
import { predictionArrows, resultLabel, scoreMove, summarize } from "../scoring";
import type { AppConfig, ArrowSpec } from "../types";
import type { usePlayGame } from "../usePlayGame";

type Props = {
  config: AppConfig;
  play: ReturnType<typeof usePlayGame>;
  modelId: string | null;
  topK: number;
  boardSize: number;
  onModel: (id: string) => void;
  onReview: () => void;
  setupOpen: boolean;
  setSetupOpen: (open: boolean) => void;
};

export default function PlayView({ config, play, modelId, topK, boardSize, onModel, onReview, setupOpen, setSetupOpen }: Props) {
  const { game } = play;
  const [overClosedFor, setOverClosedFor] = useState<number | null>(null);
  const [showEarly, setShowEarly] = useState(false);

  const level = config.bot_levels.find((l) => l.id === game?.botLevel);
  const botLabel = level ? `${level.name} ~${level.approx_elo}` : "";
  const userTurns = game?.turns.filter((t) => t.by === "user") ?? [];
  const lastUser = userTurns[userTurns.length - 1];
  const lastScore = lastUser && modelId && lastUser.predictions?.[modelId]
    ? scoreMove(lastUser.predictions[modelId], lastUser.played.uci, topK) : null;
  const sum = modelId ? summarize(game?.turns ?? [], modelId, topK) : null;

  // No arrows while you play: the result pill and strip show how the model did. The toggle
  // draws the model's top-k for your turn before you move.
  const arrows: ArrowSpec[] = game && modelId && showEarly && game.phase === "your-turn" && game.pending
    ? predictionArrows(game.pending[modelId], topK, "pred") : [];

  const start = (lvl: string, color: ColorChoice) => { setSetupOpen(false); setShowEarly(false); play.start(lvl, color); };
  const over = game?.phase === "over" && game.result;
  const showOver = over && overClosedFor !== game!.id && !setupOpen;
  const yourTurnNumber = game && (game.phase === "your-turn" || game.phase === "predicting") ? moveNumberOf(game.fen) : undefined;

  return (
    <div className="play">
      <div className="pbar" style={{ width: boardSize }}>
        <div className="avatar">🤖</div><b>Bot</b><span className="muted">{botLabel}</span>
        <span className="spacer" />
        {game?.phase === "bot-thinking" && !game.error && <span className="pill wait">thinking…</span>}
      </div>

      <Board
        fen={game?.fen ?? START_FEN}
        orientation={game?.orientation ?? "white"}
        size={boardSize}
        arrows={arrows}
        lastMove={game?.lastMove}
        movable={game?.phase === "your-turn" ? game.userColor : null}
        onMove={play.userMove}
      />

      <div className="pbar" style={{ width: boardSize }}>
        <div className="avatar">🙂</div><b>You</b><span className="muted">{game ? capital(game.userColor) : ""}</span>
        <span className="spacer" />
        {game?.phase === "predicting" && !game.error && <span className="muted small">model predicting…</span>}
        {lastUser && lastScore && (
          <span className={`pill ${lastScore.result}`}>{moveLabel(lastUser)} · {resultLabel(lastScore, topK)}</span>
        )}
      </div>

      {game?.error && (
        <div className="error" style={{ width: boardSize }}>
          <span>Something went wrong, try again. <span className="muted small">({game.error.message})</span></span>
          <button className="btn sm" onClick={game.error.retry}>Retry</button>
        </div>
      )}

      <div className="card" style={{ width: boardSize }}>
        <div className="row">
          <h5>Your moves</h5><span className="spacer" />
          {sum && sum.moves > 0 && (
            <span className="mono small"><b>Top-1</b> {sum.top1}/{sum.moves}{topK > 1 && <> · <b>Top-{topK}</b> {sum.topk}/{sum.moves}</>}</span>
          )}
        </div>
        {userTurns.length === 0 && yourTurnNumber === undefined
          ? <div className="muted small" style={{ marginTop: 6 }}>Each of your moves gets a tile here once you play it.</div>
          : <PredictionStrip turns={userTurns} modelId={modelId} topK={topK}
              pendingNumber={game?.phase === "your-turn" ? yourTurnNumber : undefined} />}
        {!modelId && <div className="muted small" style={{ marginTop: 6 }}>No models are loaded, so there are no predictions.</div>}
      </div>

      <div className="row" style={{ width: boardSize }}>
        <button className="btn sm" onClick={play.resign} disabled={!game || game.phase === "over"}>⚑ Resign</button>
        <button className="btn sm" onClick={play.flip} disabled={!game}>⇅ Flip</button>
        <button className="btn sm" onClick={() => setSetupOpen(true)}>＋ New game</button>
        <span className="spacer" />
        {over && overClosedFor === game!.id ? (
          <button className="btn sm primary" onClick={() => setOverClosedFor(null)}>Game over · results</button>
        ) : (
          <label className="toggle">
            <input type="checkbox" checked={showEarly} onChange={(e) => setShowEarly(e.target.checked)} />
            <span className="sw2" />Show predictions before I move
          </label>
        )}
      </div>

      {(setupOpen || !game) && (
        <NewGameDialog levels={config.bot_levels} defaultLevel={game?.botLevel ?? config.default_bot_level}
          onStart={start} onCancel={game ? () => setSetupOpen(false) : undefined} />
      )}

      {showOver && (
        <GameOverDialog
          result={game!.result!} turns={game!.turns} userColor={game!.userColor} botLabel={botLabel}
          models={config.models} modelId={modelId} topK={topK} onModel={onModel}
          onReview={onReview}
          onNewGame={() => setSetupOpen(true)}
          onCopyPgn={() => copyText(buildPgn(game!.turns, game!.userColor, `Bot (${botLabel})`, game!.result))}
          onClose={() => setOverClosedFor(game!.id)}
        />
      )}
    </div>
  );
}
