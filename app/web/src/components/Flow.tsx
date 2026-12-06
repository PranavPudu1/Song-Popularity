import { useEffect, useMemo, useRef, type CSSProperties } from "react";
import { flushSync } from "react-dom";
import type { FeatureMeta, FeatureValue, Report, Song } from "../lib/types";
import { streams, times } from "../lib/format";
import { reducedMotion } from "../lib/hooks";
import { Cover } from "./Cover";
import { display } from "./Controls";
import { SongSearch } from "./SongSearch";

/**
 * Swap one step of the flow for the next with a short cross-fade, and let the picked cover travel to its new place.
 * Falls back to an instant swap where the browser has no view transitions or the person asked for less motion.
 */
export function withTransition(update: () => void) {
  const start = (document as unknown as { startViewTransition?: (cb: () => void) => { finished: Promise<unknown> } }).startViewTransition;
  const run = () => {
    flushSync(update);
    window.scrollTo(0, 0);
  };
  if (typeof start !== "function" || reducedMotion()) {
    run();
    return;
  }
  const root = document.documentElement;
  root.classList.add("vt");
  const transition = start.call(document, run);
  transition.finished.catch(() => undefined).then(() => root.classList.remove("vt"));
}

const STEPS = ["Pick a song", "What each model knows", "How the models learned", "Compare the two estimates"];

/** The four steps, shown at the top of every screen of the flow. A step with a handler in `go` can be clicked. */
export function Steps({ current, go }: { current: 1 | 2 | 3 | 4; go?: Partial<Record<number, (() => void) | undefined>> }) {
  return (
    <ol className="waysteps" aria-label="Four steps">
      {STEPS.map((label, i) => {
        const n = i + 1;
        const state = n === current ? "now" : n < current ? "done" : "next";
        const jump = go?.[n];
        const inner = (
          <>
            <span className="step-n">
              {state === "done" ? (
                <svg viewBox="0 0 16 16" width="13" height="13" role="img" aria-label={`Step ${n}, done`}>
                  <path d="M3.5 8.6l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              ) : (
                n
              )}
            </span>
            <span className="step-label">{label}</span>
          </>
        );
        return (
          <li key={label} className={`step is-${state}`} aria-current={n === current ? "step" : undefined}>
            {jump ? (
              <button type="button" onClick={jump}>
                {inner}
              </button>
            ) : (
              <span>{inner}</span>
            )}
          </li>
        );
      })}
    </ol>
  );
}

/** The best-known songs of a pool, at most two per artist group so one artist cannot fill the shelf. */
function shelfPick(pool: Song[], n: number): Song[] {
  const perGroup = new Map<string, number>();
  const out: Song[] = [];
  for (const s of [...pool].filter((x) => x.cover).sort((a, b) => b.streams - a.streams)) {
    const seen = perGroup.get(s.group_key) ?? 0;
    if (seen >= 2) continue;
    perGroup.set(s.group_key, seen + 1);
    out.push(s);
    if (out.length === n) break;
  }
  return out;
}

const DRIFT = 16; // px per second

type PickFn = (song: Song, from?: HTMLElement | null) => void;

/**
 * A row of covers that drifts slowly on its own and loops. It stops while the pointer or keyboard focus is on it,
 * and can be scrolled by hand like any other row.
 */
function Shelf({ label, songs, reverse, onPick }: { label: string; songs: Song[]; reverse?: boolean; onPick: PickFn }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const tracks = el.querySelectorAll<HTMLElement>(".shelf-track");
    if (tracks.length < 2) return;
    const period = () => tracks[1].offsetLeft - tracks[0].offsetLeft;

    // Keep a hand-scrolled row inside one copy of the list so it never runs out.
    const wrap = () => {
      const p = period();
      if (p > 0 && el.scrollLeft >= p) el.scrollLeft -= p;
    };
    el.addEventListener("scroll", wrap, { passive: true });
    if (reverse) el.scrollLeft = period() - 1;
    if (reducedMotion()) return () => el.removeEventListener("scroll", wrap);

    let pos = el.scrollLeft;
    let last = performance.now();
    let held = false;
    let resumeAt = 0;
    let raf = 0;
    const tick = (now: number) => {
      const dt = Math.min(64, now - last);
      last = now;
      if (!held && now >= resumeAt) {
        const p = period();
        pos += ((reverse ? -1 : 1) * DRIFT * dt) / 1000;
        if (p > 0) {
          if (pos >= p) pos -= p;
          else if (pos <= 0) pos += p;
        }
        el.scrollLeft = pos;
      } else {
        pos = el.scrollLeft;
      }
      raf = requestAnimationFrame(tick);
    };
    const hold = () => {
      held = true;
    };
    const release = () => {
      held = false;
      resumeAt = performance.now() + 700;
    };
    el.addEventListener("pointerenter", hold);
    el.addEventListener("pointerleave", release);
    el.addEventListener("focusin", hold);
    el.addEventListener("focusout", release);
    el.addEventListener("touchstart", hold, { passive: true });
    el.addEventListener("touchend", release, { passive: true });
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      el.removeEventListener("scroll", wrap);
      el.removeEventListener("pointerenter", hold);
      el.removeEventListener("pointerleave", release);
      el.removeEventListener("focusin", hold);
      el.removeEventListener("focusout", release);
      el.removeEventListener("touchstart", hold);
      el.removeEventListener("touchend", release);
    };
  }, [reverse, songs]);

  const tiles = (copy: boolean) => (
    <ul className="shelf-track" aria-hidden={copy || undefined}>
      {songs.map((s) => (
        <li key={s.id}>
          <button type="button" className="tile" tabIndex={copy ? -1 : undefined} onClick={(e) => onPick(s, e.currentTarget.querySelector<HTMLElement>(".cover"))}>
            <Cover title={s.track} src={s.cover} size={148} radius={12} />
            <span className="tile-track">{s.track}</span>
            <span className="tile-artist">{s.artists}</span>
          </button>
        </li>
      ))}
    </ul>
  );

  return (
    <section className="shelf" aria-label={label}>
      <div className="shelf-scroll" ref={ref}>
        {tiles(false)}
        {tiles(true)}
      </div>
    </section>
  );
}

/** Step 1: choose a real song from the data, or make one up. */
export function Picker({
  songs,
  onPick,
  onRandom,
  onOwn,
}: {
  songs: Song[];
  onPick: PickFn;
  onRandom: () => void;
  onOwn: () => void;
}) {
  const heldOut = useMemo(() => shelfPick(songs.filter((s) => s.split === "test"), 28), [songs]);
  const rest = useMemo(() => shelfPick(songs.filter((s) => s.split === "dev"), 28), [songs]);

  return (
    <div className="entry stage">
      <Steps current={1} />

      <header className="pick-head">
        <h1 className="pick-title">
          <span>Pick a hit song.</span> <span>Two models estimate its Spotify streams.</span>
        </h1>
        <p className="pick-sub">One model knows only the song. The other also knows its playlists and charts.</p>
      </header>

      <div className="pick-find">
        <SongSearch songs={songs} onPick={(s) => onPick(s)} hideStreams />
        <button type="button" className="btn" onClick={onRandom}>
          Pick one for me
        </button>
        <button type="button" className="btn" onClick={onOwn}>
          Make up a song
        </button>
      </div>

      <div className="shelves">
        <Shelf label="Songs held out of training" songs={heldOut} onPick={onPick} />
        <Shelf label="More songs" songs={rest} reverse onPick={onPick} />
      </div>

      <p className="pick-foot">
        <span className="snapshot-dot" aria-hidden="true" />
        <span>
          <strong>A snapshot, not a forecast.</strong> All {songs.length} songs were already hits when their streams were counted in mid-2023.
        </span>
      </p>
    </div>
  );
}

function shown(meta: FeatureMeta, v: FeatureValue | undefined): string {
  if (v === null || v === undefined) return "No data";
  if (meta.kind === "choice") return String(v);
  return display(meta, typeof v === "number" ? v : null);
}

/** One group of columns from the picked song's row: every column, with this song's own value. */
function Segment({ kind, name, about, metas, song }: { kind: "sound" | "release" | "reach"; name: string; about: string; metas: FeatureMeta[]; song: Song }) {
  return (
    <section className={`rowseg is-${kind}`}>
      <h2 className="rowseg-name">
        {name} <span className="rowseg-count">{metas.length} columns</span>
      </h2>
      <p className="rowseg-about">{about}</p>
      <dl className={`cells ${metas.length <= 3 ? "one" : ""}`}>
        {metas.map((m) => (
          <div key={m.name} title={m.description}>
            <dt>{m.label}</dt>
            <dd>{shown(m, song.features[m.name])}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/** The picked song, small, at the top of steps 2 and 3. Its cover is the one that travels between screens. */
function SongChip({ song }: { song: Song }) {
  return (
    <div className="xp-song">
      <span className="xp-cover">
        <Cover title={song.track} src={song.cover} size={56} radius={11} />
      </span>
      <div className="xp-names">
        <p className="xp-track">{song.track}</p>
        <p className="xp-artist">{song.artists}</p>
      </div>
    </div>
  );
}

/** Step 2: the picked song as one row of data, and how much of it each model reads. */
export function Explainer({ report, song, onNext, onBack }: { report: Report; song: Song; onNext: () => void; onBack: () => void }) {
  const sound = report.features.filter((f) => f.group === "audio");
  const release = report.features.filter((f) => f.group === "release");
  const reach = report.features.filter((f) => f.group !== "audio" && f.group !== "release");
  const nA = sound.length + release.length;
  const nB = nA + reach.length;

  return (
    <div className="entry stage">
      <Steps current={2} go={{ 1: onBack, 3: onNext }} />

      <header className="xp-head">
        <SongChip song={song} />
        <h1 className="xp-title">
          <span>This song is one row of data.</span> <span>Each model reads part of it.</span>
        </h1>
        <p className="xp-sub">
          A model is a formula learned from examples. It reads some of these columns and estimates the hidden one. Every column comes from the public Kaggle
          dataset “{report.meta.dataset.name}”, recorded in mid-2023.
        </p>
      </header>

      <div className="datarow">
        <Segment kind="sound" name="Sound" about="How the track sounds: tempo, key, and scores from 0 to 100%." metas={sound} song={song} />
        <Segment kind="release" name="Release" about="When it came out, and how many artists are on it." metas={release} song={song} />
        <Segment kind="reach" name="Reach" about="How many playlists and charts include it, on four platforms." metas={reach} song={song} />
        <section className="rowseg is-target">
          <h2 className="rowseg-name">
            Total streams <span className="rowseg-count">1 column</span>
          </h2>
          <p className="rowseg-about">How many times the song has been played on Spotify.</p>
          <div className="redact" role="img" aria-label="Hidden">
            <i />
            <i />
            <i />
          </div>
          <p className="redact-note">Hidden from both models. This is the number they estimate.</p>
        </section>

        <div className="reads a">
          <span className="reads-line" aria-hidden="true" />
          <p>
            <i className="swatch a" aria-hidden="true" />
            <span>
              <strong>The song alone</strong> reads these {nA} columns. All of them were known the day the song came out.
            </span>
          </p>
        </div>
        <div className="reads b">
          <span className="reads-line" aria-hidden="true" />
          <p>
            <i className="swatch b" aria-hidden="true" />
            <span>
              <strong>Plus platform reach</strong> reads all {nB}. Playlists and charts pile up as a song gets streamed, so reach already reflects some of its popularity.
            </span>
          </p>
        </div>

        <div className="xp-actions">
          <button type="button" className="btn primary big" onClick={onNext}>
            See how the models learned
          </button>
          <button type="button" className="btn" onClick={onBack}>
            Pick a different song
          </button>
        </div>
      </div>
    </div>
  );
}

const GLOSS: Record<string, string> = {
  "Mean baseline": "No learning: always answers the average",
  "Linear regression": "Gives each column a weight and adds up",
  Ridge: "The same, with the weights kept small",
  "Random forest": "Hundreds of yes/no decision trees, averaged",
  "Gradient boosting": "Trees added one by one, each fixing earlier misses",
};

/** Step 3: how a model learns, how a miss is counted, and why this method was chosen, in plain words. */
export function Learned({
  report,
  song,
  onShow,
  onBack,
  onPick,
}: {
  report: Report;
  song: Song | null;
  onShow: () => void;
  onBack?: () => void;
  onPick: () => void;
}) {
  const split = report.data.split;
  const eda = report.data.eda;
  const order = report.models.order;
  const chosen = report.models.chosen;
  const err = (set: "A" | "B", model: string) => report.cv[set][model]?.rmse_log.mean ?? 0;
  const longest = Math.max(...order.flatMap((m) => [err("A", m), err("B", m)]), 0.01);
  const folds = report.cv.B[order[0]]?.rmse_log.folds.length ?? 5;
  // RMSE on log streams, read as a multiple: 0.69 is a miss of about 2 times.
  const off = (rmse: number) => `${times(Math.exp(rmse))} off`;

  return (
    <div className="entry stage">
      <Steps current={3} go={{ 1: onPick, 2: onBack, 4: onShow }} />

      <header className="xp-head">
        <h1 className="xp-title">How the models learned</h1>
      </header>

      <div className="learn">
        <section className="learn-card is-split">
          <h2 className="learn-name">
            1. Learn from examples
          </h2>
          <div>
            <div className="splitbar" role="img" aria-label={`${split.n_dev} songs to learn from, ${split.n_test} held back for the test`}>
              <i className="dev" style={{ flexGrow: split.n_dev }} />
              <i className="test" style={{ flexGrow: split.n_test }} />
            </div>
            <div className="splitkey" aria-hidden="true">
              <span>{split.n_dev} songs to learn from</span>
              <span>{split.n_test} held back</span>
            </div>
          </div>
          <p>
            Nobody writes the formula by hand. A model studies {split.n_dev} songs with the real stream count showing, then estimates {split.n_test} songs it never
            saw, and we compare. An artist’s songs all sit on one side, so it cannot just recognise the artist.
            {song && (
              <>
                {" "}
                <strong>{song.track}</strong> is one of the {song.split === "test" ? `${split.n_test} held back` : `${split.n_dev}, so its estimates come from a copy of the model that skipped its artist`}.
              </>
            )}
          </p>
        </section>

        <section className="learn-card is-log">
          <h2 className="learn-name">
            2. Count a miss as “times off”
          </h2>
          <div className="logruler" role="img" aria-label="A log scale: 1 million, 10 million, 100 million, 1 billion. Each step is ten times more.">
            <span>1M</span>
            <i>×10</i>
            <span>10M</span>
            <i>×10</i>
            <span>100M</span>
            <i>×10</i>
            <span>1B</span>
          </div>
          <p>
            Streams run from {streams(eda.streams_min)} to {streams(eda.streams_max)}. Being 100M off is tiny for a giant hit and huge for a small one, so a miss is
            counted as a multiple: 2× off means the same for both. That is a log scale.
          </p>
        </section>

        <section className="learn-card is-algo">
          <h2 className="learn-name">
            3. Try five methods, keep the best
          </h2>
          <p>
            Why five? To see whether a smarter method helps. Each bar is how far off a method was on songs it had not seen. <strong>Shorter is better.</strong>
          </p>
          <div className="algo">
            <div className="algo-legend">
              <span>
                <i className="swatch a" aria-hidden="true" />
                Reading the song alone
              </span>
              <span>
                <i className="swatch b" aria-hidden="true" />
                Reading reach as well
              </span>
            </div>
            {order.map((m, i) => {
              const won = chosen.A === m || chosen.B === m;
              return (
                <div className={`algo-row ${won ? "is-chosen" : ""}`} key={m}>
                  <div className="algo-name">
                    <strong>
                      {m}
                      {won && <span className="algo-tag">Chosen</span>}
                    </strong>
                    <span>{GLOSS[m] ?? ""}</span>
                  </div>
                  <div className="algo-bars" style={{ "--i": i } as CSSProperties}>
                    <div className="algo-bar a" style={{ "--w": err("A", m) / longest } as CSSProperties}>
                      <i />
                      {off(err("A", m))}
                    </div>
                    <div className="algo-bar b" style={{ "--w": err("B", m) / longest } as CSSProperties}>
                      <i />
                      {off(err("B", m))}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          <p>
            {chosen.A === chosen.B ? (
              <>
                <strong>{chosen.B}</strong> missed by the least on both sets of columns, so it makes the two estimates you are about to see.
              </>
            ) : (
              <>
                <strong>{chosen.A}</strong> missed by the least for the song alone and <strong>{chosen.B}</strong> with reach, so they make the two estimates.
              </>
            )}{" "}
            The bars are RMSE on log streams, averaged over {folds} rounds of cross-validation.
          </p>
        </section>
      </div>

      <div className="flow-actions">
        {onBack && (
          <button type="button" className="btn" onClick={onBack}>
            Back
          </button>
        )}
        <button type="button" className="btn primary big" onClick={onShow}>
          Show the two estimates
        </button>
      </div>
    </div>
  );
}
