import { useWidth, useAnimatedNumber } from "../lib/hooks";
import { streams } from "../lib/format";

export const METER_DOMAIN: [number, number] = [6, 9.75]; // log10 streams: 1M to about 5.6B
export const METER_BINS = 60;

const TICKS = [
  { v: 6, label: "1M" },
  { v: 7, label: "10M" },
  { v: 8, label: "100M" },
  { v: 9, label: "1B" },
];

/** Count songs into equal-width bins of log10(streams) for the backdrop. */
export function meterHistogram(allStreams: number[]): number[] {
  const bins = new Array<number>(METER_BINS).fill(0);
  const [d0, d1] = METER_DOMAIN;
  for (const s of allStreams) {
    const t = (Math.log10(Math.max(s, 1)) - d0) / (d1 - d0);
    bins[Math.max(0, Math.min(METER_BINS - 1, Math.floor(t * METER_BINS)))]++;
  }
  return bins;
}

/**
 * A level meter for streams. Like a volume meter it is logarithmic: each labelled step is
 * ten times the one before. The bars behind are the 947 songs in the data; the lit ones
 * fall inside the model's 80% range.
 */
export function Meter({
  tone,
  pred,
  lo,
  hi,
  actual,
  hist,
}: {
  tone: "frost" | "green";
  pred: number;
  lo: number;
  hi: number;
  actual: number | null;
  hist: number[];
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const aPred = useAnimatedNumber(pred);
  const aLo = useAnimatedNumber(lo);
  const aHi = useAnimatedNumber(hi);

  const W = Math.max(width, 240);
  const H = 104;
  const padX = 6;
  const base = 66;
  const top = 8;
  const [d0, d1] = METER_DOMAIN;
  const x = (logv: number) => padX + ((Math.max(d0, Math.min(d1, logv)) - d0) / (d1 - d0)) * (W - padX * 2);
  const xs = (s: number) => x(Math.log10(Math.max(s, 1)));
  const binW = (W - padX * 2) / METER_BINS;
  const maxCount = Math.max(...hist, 1);
  const color = tone === "green" ? "var(--green)" : "var(--frost)";
  const loX = xs(aLo);
  const hiX = xs(aHi);
  const pX = xs(aPred);
  const logLo = Math.log10(Math.max(aLo, 1));
  const logHi = Math.log10(Math.max(aHi, 1));

  return (
    <div ref={ref} className={`meter ${tone}`}>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Predicted ${streams(pred)} streams, likely between ${streams(lo)} and ${streams(hi)}${actual ? `. Actual ${streams(actual)}.` : "."}`}>
        {hist.map((c, i) => {
          const h = c === 0 ? 0 : Math.max(2.5, (c / maxCount) * (base - top));
          const mid = d0 + ((i + 0.5) / METER_BINS) * (d1 - d0);
          const lit = mid >= logLo && mid <= logHi;
          return (
            <rect
              key={i}
              x={padX + i * binW + 1}
              y={base - h}
              width={Math.max(1, binW - 2)}
              height={h}
              rx={Math.min(2, (binW - 2) / 2)}
              fill={lit ? color : "rgba(255,255,255,0.13)"}
              opacity={lit ? 0.62 : 1}
            />
          );
        })}

        <line x1={padX} x2={W - padX} y1={base + 7} y2={base + 7} stroke="var(--axis)" strokeWidth={1} />
        <rect className="meter-band" x={loX} y={base + 4.5} width={Math.max(3, hiX - loX)} height={5} rx={2.5} fill={color} />

        {actual !== null && (
          <g transform={`translate(${xs(actual)},0)`} className="meter-actual">
            <line y1={top - 2} y2={base + 7} stroke="#ffffff" strokeWidth={1.5} opacity={0.85} />
            <path d={`M0 ${base + 1.5} l5.5 5.5 l-5.5 5.5 l-5.5 -5.5 z`} fill="#ffffff" stroke="var(--bg)" strokeWidth={2} />
          </g>
        )}

        <g transform={`translate(${pX},0)`} className="meter-needle">
          <line y1={top - 6} y2={base + 7} stroke={color} strokeWidth={2.5} strokeLinecap="round" />
          <circle cy={base + 7} r={6} fill={color} stroke="var(--bg)" strokeWidth={2} />
        </g>

        {TICKS.map((t) => (
          <g key={t.v} transform={`translate(${x(t.v)},0)`}>
            <line y1={base + 7} y2={base + 13} stroke="var(--axis)" strokeWidth={1} />
            <text y={base + 29} textAnchor={t.v === 6 ? "start" : "middle"} className="meter-tick">
              {t.label}
            </text>
          </g>
        ))}
        <text x={W - padX} y={base + 29} textAnchor="end" className="meter-tick">
          each step ×10
        </text>
      </svg>
    </div>
  );
}
