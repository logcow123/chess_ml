import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "./api";
import TopBar from "./components/TopBar";
import type { AppConfig, Predictions } from "./types";
import { usePlayGame } from "./usePlayGame";
import AnalysisView, { initialAnalysis, type AnalysisState } from "./views/AnalysisView";
import PlayView from "./views/PlayView";
import ReviewView from "./views/ReviewView";

type View = "play" | "review" | "analysis";

function useBoardSize(max: number) {
  const calc = () => Math.max(280, Math.min(max, window.innerWidth - 48, window.innerHeight - 230));
  const [size, setSize] = useState(calc);
  useEffect(() => {
    const onResize = () => setSize(calc());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }); // eslint-disable-line react-hooks/exhaustive-deps
  return size;
}

export default function App() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [view, setView] = useState<View>("play");
  const [mainView, setMainView] = useState<"play" | "review">("play");
  const [modelId, setModelId] = useState<string | null>(null);
  const [topK, setTopK] = useState(3);
  const [reviewIndex, setReviewIndex] = useState(0);
  const [setupOpen, setSetupOpen] = useState(true);
  const [analysis, setAnalysis] = useState<AnalysisState>(initialAnalysis);
  const analysisCache = useRef(new Map<string, Predictions>());
  const play = usePlayGame();
  const playSize = useBoardSize(560);
  const sideSize = useBoardSize(540);

  const loadConfig = useCallback(() => {
    setConfigError(null);
    api.getConfig()
      .then((c) => { setConfig(c); setModelId(c.default_model); setTopK(c.default_top_k); })
      .catch((e) => setConfigError(e instanceof Error ? e.message : String(e)));
  }, []);
  useEffect(loadConfig, [loadConfig]);

  const goView = (v: View) => {
    setView(v);
    if (v !== "analysis") setMainView(v);
  };

  const startNewGame = () => { setMainView("play"); setView("play"); setSetupOpen(true); };

  return (
    <div className="app">
      <TopBar config={config} view={view} mainView={mainView} onView={goView}
        modelId={modelId} onModel={setModelId} topK={topK} onTopK={setTopK} />
      <main className="main">
        {configError && (
          <div className="empty">
            <p>Can't reach the server: {configError}</p>
            <button className="btn" onClick={loadConfig}>Try again</button>
          </div>
        )}
        {!config && !configError && <div className="empty muted">Loading models…</div>}
        {config && view === "play" && (
          <PlayView config={config} play={play} modelId={modelId} topK={topK} boardSize={playSize}
            onModel={setModelId} onReview={() => { setReviewIndex(0); goView("review"); }}
            setupOpen={setupOpen} setSetupOpen={setSetupOpen} />
        )}
        {config && view === "review" && play.game && (
          <ReviewView config={config} turns={play.game.turns} userColor={play.game.userColor}
            modelId={modelId} topK={topK} index={reviewIndex} onIndex={setReviewIndex}
            onModel={setModelId} onNewGame={startNewGame} boardSize={sideSize} />
        )}
        {config && view === "analysis" && (
          <AnalysisView config={config} state={analysis} setState={setAnalysis} cache={analysisCache.current}
            modelId={modelId} topK={topK} boardSize={sideSize} />
        )}
      </main>
    </div>
  );
}
