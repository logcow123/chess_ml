import { useEffect, useRef, useState, type ReactNode } from "react";

type Item = { value: string; label: ReactNode; detail?: ReactNode; chip?: string | null };

type Props = {
  caption: string;
  value: string | null;
  display: ReactNode;
  items: Item[];
  onChange: (value: string) => void;
  width?: number;
  disabled?: boolean;
};

export default function Dropdown({ caption, value, display, items, onChange, width, disabled }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);

  return (
    <div className="dd-wrap" ref={ref} style={{ width }}>
      <button className="dd" onClick={() => setOpen((o) => !o)} disabled={disabled} aria-expanded={open}>
        <div className="dd-text"><small>{caption}</small>{display}</div>
        <span className="car">{open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <div className="menu" role="listbox">
          {items.map((it) => (
            <button key={it.value} className={`it ${it.value === value ? "on" : ""}`} role="option"
              aria-selected={it.value === value}
              onClick={() => { onChange(it.value); setOpen(false); }}>
              <span className="check">{it.value === value ? "✓" : ""}</span>
              <div className="grow">
                <b>{it.label}</b>{it.chip && <span className="chip">{it.chip}</span>}
                {it.detail && <div className="muted small">{it.detail}</div>}
              </div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
