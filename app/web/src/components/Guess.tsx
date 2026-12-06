import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import type { Song } from "../lib/types";
import { monthName, streams, times } from "../lib/format";
import { useWidth } from "../lib/hooks";
import { Cover } from "./Cover";
import { METER_BINS, METER_DOMAIN } from "./Meter";

const STEPS = 600;
const [D0, D1] = METER_DOMAIN;
const toStreams = (pos: number) => Math.pow(10, D0 + (pos / STEPS) * (D1 - D0));
const off = (guess: number, actual: number) => Math.max(guess, actual) / Math.max(1, Math.min(guess, actual));
const offText = (f: number) => (f < 1.095 ? `within ${Math.max(1, Math.round((f - 1) * 100))}%` : `off by ${times(f)}`);

function shuffle<T>(arr: T[]): T[] {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function Strip({ hist, marks }: { hist: number[]; marks: { value: number; color: string; label: string }[] }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const W = Math.max(width, 260);
  const H = 122;
  const base = 70;
  const pad = 8;
  const x = (s: number) => pad + ((Math.max(D0, Math.min(D1, Math.log10(Math.max(s, 1)))) - D0) / (D1 - D0)) * (W - pad * 2);
  const binW = (W - pad * 2) / METER_BINS;
  const max = Math.max(...hist, 1);
  const ordered = [...marks].sort((a, b) => a.value - b.value);
  return (
    <div ref={ref} className="guess-strip">
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={marks.map((m) => `${m.label} ${streams(m.value)}`).join(", ")}>
        {hist.map((c, i) => {
          const h = c === 0 ? 0 : Math.max(2.5, (c / max) * (base - 10));
          return <rect key={i} x={pad + i * binW + 1} y={base - h} width={Math.max(1, binW - 2)} height={h} rx={1.5} fill="rgba(255,255,255,0.13)" />;
        })}
        <line x1={pad} x2={W - pad} y1={base + 6} y2={base + 6} stroke="var(--axis)" />
        {[6, 7, 8, 9].map((t) => (
          <text key={t} x={x(Math.pow(10, t))} y={H - 4} textAnchor={t === 6 ? "start" : "middle"} className="meter-tick">
            {["1M", "10M", "100M", "1B"][t - 6]}
          </text>
        ))}
        {ordered.map((m) => (
          <g key={m.label} transform={`translate(${x(m.value)},0)`}>
            <line y1={6} y2={base + 6} stroke={m.color} strokeWidth={2.5} strokeLinecap="round" />
            <circle cy={base + 6} r={6} fill={m.color} stroke="var(--bg)" strokeWidth={2} />
          </g>
        ))}
      </svg>
    </div>
  );
}

/**
 * A round for the audience: guess a held-out song's streams, then see the model's guess
 * and the truth. Scoring uses the same idea as the model's error: off by what factor?
 */
export function Guess({ songs, hist, onClose, onOpenSong }: { songs: Song[]; hist: number[]; onClose: () => void; onOpenSong: (s: Song) => void }) {
  const deck = useMemo(() => shuffle(songs.filter((s) => s.cover)), [songs]);
  const [round, setRound] = useState(0);
  const [pos, setPos] = useState(Math.round(STEPS * 0.55));
  const [revealed, setRevealed] = useState(false);
  const [score, setScore] = useState({ you: 0, model: 0 });
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const song = deck[round % deck.length];
  const guess = toStreams(pos);

  useEffect(() => {
    dialogRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
    };
  }, [onClose]);

  const yourOff = off(guess, song.streams);
  const modelOff = off(song.pred.B.streams, song.streams);
  const youWin = yourOff < modelOff;

  const reveal = () => {
    setRevealed(true);
    setScore((s) => (youWin ? { ...s, you: s.you + 1 } : { ...s, model: s.model + 1 }));
  };
  const next = () => {
    setRound((r) => r + 1);
    setRevealed(false);
    setPos(Math.round(STEPS * 0.55));
  };

  const marks = revealed
    ? [
        { value: guess, color: "#ffffff", label: "Your guess" },
        { value: song.pred.B.streams, color: "var(--green)", label: "Model" },
        { value: song.streams, color: "var(--warn)", label: "Real count" },
      ]
    : [{ value: guess, color: "#ffffff", label: "Your guess" }];

  return (
    <div className="overlay" role="presentation" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="glass guess" role="dialog" aria-modal="true" aria-labelledby="guess-title" tabIndex={-1} ref={dialogRef}>
        <header className="spread">
          <div>
            <h2 className="h2" id="guess-title">
              Beat the model
            </h2>
            <p className="muted">A song the model never trained on. How many Spotify streams did it have by mid-2023?</p>
          </div>
          <div className="row">
            <span className="chip">You {score.you}</span>
            <span className="chip green">Model {score.model}</span>
            <button type="button" className="btn" onClick={onClose}>
              Close
            </button>
          </div>
        </header>

        <div className="guess-song">
          <Cover title={song.track} src={song.cover} size={120} radius={14} />
          <div>
            <div className="guess-track">{song.track}</div>
            <div className="muted">{song.artists}</div>
            <div className="small">
              Released {monthName(song.month)} {song.year}
            </div>
          </div>
          <div className="guess-figure">
            <div className="small">{revealed ? "Your guess" : "Drag to guess"}</div>
            <div className="guess-value num">{streams(guess)}</div>
          </div>
        </div>

        <Strip hist={hist} marks={marks} />
        <input
          className="guess-slider"
          type="range"
          min={0}
          max={STEPS}
          value={pos}
          disabled={revealed}
          aria-label="Your guess for the number of streams"
          aria-valuetext={`${streams(guess)} streams`}
          style={{ "--p": `${(pos / STEPS) * 100}%` } as CSSProperties}
          onChange={(e) => setPos(Number(e.target.value))}
        />

        {revealed ? (
          <div className="guess-result">
            <div className="guess-cards">
              <div className="guess-card">
                <span className="guess-key" style={{ background: "#fff" }} />
                <span className="small">You</span>
                <strong className="num">{streams(guess)}</strong>
                <span className="muted">{offText(yourOff)}</span>
              </div>
              <div className="guess-card">
                <span className="guess-key" style={{ background: "var(--green)" }} />
                <span className="small">Model, with platform reach</span>
                <strong className="num">{streams(song.pred.B.streams)}</strong>
                <span className="muted">{offText(modelOff)}</span>
              </div>
              <div className="guess-card">
                <span className="guess-key" style={{ background: "var(--warn)" }} />
                <span className="small">Real count</span>
                <strong className="num">{streams(song.streams)}</strong>
                <span className="muted">the song alone guessed {streams(song.pred.A.streams)}</span>
              </div>
            </div>
            <p className="guess-verdict">
              {youWin ? "You were closer this round." : "The model was closer this round."}{" "}
              <span className="muted">Closer means a smaller ratio between guess and truth, which is how the model is scored too.</span>
            </p>
            <div className="row">
              <button type="button" className="btn primary" onClick={next}>
                Next song
              </button>
              <button type="button" className="btn" onClick={() => onOpenSong(song)}>
                Open this song in the predictor
              </button>
            </div>
          </div>
        ) : (
          <div className="row">
            <button type="button" className="btn primary" onClick={reveal}>
              Lock in {streams(guess)}
            </button>
            <button type="button" className="btn" onClick={next}>
              Skip this song
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
