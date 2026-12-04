import type { AppConfig } from "../types";
import Dropdown from "./Dropdown";

type Props = {
  config: AppConfig | null;
  view: "play" | "review" | "analysis";
  mainView: "play" | "review";
  onView: (v: "play" | "review" | "analysis") => void;
  modelId: string | null;
  onModel: (id: string) => void;
  topK: number;
  onTopK: (k: number) => void;
};

export default function TopBar({ config, view, mainView, onView, modelId, onModel, topK, onTopK }: Props) {
  const models = config?.models ?? [];
  const current = models.find((m) => m.id === modelId);
  return (
    <header className="topbar">
      <div className="logo">♞ Move Predictor</div>
      <nav className="tabs">
        <button className={view !== "analysis" ? "on" : ""} onClick={() => onView(mainView)}>
          {mainView === "review" ? "Review" : "Play"}
        </button>
        <button className={view === "analysis" ? "on" : ""} onClick={() => onView("analysis")}>Analysis</button>
      </nav>
      <div className="spacer" />
      <Dropdown
        caption="Model"
        value={modelId}
        display={current?.name ?? (config ? "No models loaded" : "Loading…")}
        disabled={models.length === 0}
        items={models.map((m) => ({
          value: m.id,
          label: m.name,
          detail: m.description,
          chip: m.id === config?.default_model ? "default" : m.tag,
        }))}
        onChange={onModel}
      />
      <Dropdown
        caption="Top-k"
        value={String(topK)}
        display={`Top ${topK}`}
        width={130}
        items={(config?.top_k_options ?? [1, 3, 5]).map((k) => ({ value: String(k), label: `Top ${k}` }))}
        onChange={(v) => onTopK(Number(v))}
      />
    </header>
  );
}
