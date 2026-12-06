import type { CSSProperties } from "react";
import type { FeatureMeta } from "../lib/types";
import { int, monthName } from "../lib/format";

const STEPS = 400;

export function display(meta: FeatureMeta, v: number | null): string {
  if (v === null) return "Not recorded";
  if (meta.name === "released_month") return monthName(v);
  if (meta.name === "released_year") return String(Math.round(v));
  if (meta.name === "artist_count") return Math.round(v) === 1 ? "1 artist" : `${Math.round(v)} artists`;
  if (meta.unit === "%") return `${Math.round(v)}%`;
  if (meta.unit === "BPM") return `${Math.round(v)} BPM`;
  return int(v);
}

/** One numeric input. Playlist and chart counts span four orders of magnitude, so they slide on a log scale. */
export function RangeControl({
  meta,
  value,
  onChange,
  tone,
  disabled,
}: {
  meta: FeatureMeta;
  value: number | null;
  onChange: (v: number) => void;
  tone: "frost" | "green";
  disabled?: boolean;
}) {
  const min = meta.min ?? 0;
  const max = meta.max ?? 100;
  const log = meta.scale === "log";
  const toPos = (v: number) => (log ? Math.log1p(v) / Math.log1p(max) : (v - min) / (max - min));
  const fromPos = (p: number) => (log ? Math.round(Math.expm1(p * Math.log1p(max))) : Math.round(min + p * (max - min)));
  const pos = value === null ? 0 : Math.max(0, Math.min(1, toPos(value)));
  const linearSteps = Math.round(max - min);
  const steps = log ? STEPS : Math.min(STEPS, Math.max(1, linearSteps));
  const id = `ctl-${meta.name}`;

  return (
    <div className={`ctl ${tone}`} title={meta.description}>
      <div className="ctl-top">
        <label htmlFor={id}>{meta.label}</label>
        <output className={`num ${value === null ? "is-missing" : ""}`} htmlFor={id}>
          {display(meta, value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={0}
        max={steps}
        step={1}
        disabled={disabled}
        value={Math.round(pos * steps)}
        aria-valuetext={display(meta, value)}
        style={{ "--p": `${pos * 100}%` } as CSSProperties}
        onChange={(e) => onChange(Math.max(min, Math.min(max, fromPos(Number(e.target.value) / steps))))}
      />
    </div>
  );
}

export function ChoiceControl({
  meta,
  value,
  onChange,
}: {
  meta: FeatureMeta;
  value: string | null;
  onChange: (v: string) => void;
}) {
  const options = meta.options ?? [];
  const current = value ?? "Unknown";
  const id = `ctl-${meta.name}`;
  if (options.length <= 3) {
    return (
      <div className="ctl" title={meta.description}>
        <div className="ctl-top">
          <span id={id}>{meta.label}</span>
        </div>
        <div className="seg seg-fill" role="group" aria-labelledby={id}>
          {options.map((o) => (
            <button key={o} type="button" aria-pressed={current === o} onClick={() => onChange(o)}>
              {o}
            </button>
          ))}
        </div>
      </div>
    );
  }
  return (
    <div className="ctl" title={meta.description}>
      <div className="ctl-top">
        <span id={id}>{meta.label}</span>
        <output className={current === "Unknown" ? "is-missing" : ""}>{current === "Unknown" ? "Not recorded" : current}</output>
      </div>
      <div className="keys" role="group" aria-labelledby={id}>
        {options.map((o) => (
          <button key={o} type="button" aria-pressed={current === o} onClick={() => onChange(o)} aria-label={o === "Unknown" ? "Key not recorded" : `Key ${o}`}>
            {o === "Unknown" ? "?" : o}
          </button>
        ))}
      </div>
    </div>
  );
}
