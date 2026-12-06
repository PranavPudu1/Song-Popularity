import { useEffect, useMemo, useRef, useState } from "react";
import { predict } from "../lib/api";
import { fixed, missLabel, monthName, pct, streams, times } from "../lib/format";
import { reducedMotion, useAnimatedNumber } from "../lib/hooks";
import type { Breakdown, FeatureMeta, FeatureValues, GroupKey, Prediction, Report, SetKey, SetPrediction, Song } from "../lib/types";
import { ChoiceControl, RangeControl } from "../components/Controls";
import { Cover } from "../components/Cover";
import { Meter, meterHistogram } from "../components/Meter";
import { Guess } from "../components/Guess";
import { Explainer, Learned, Picker, Steps, withTransition } from "../components/Flow";

type Stage = "pick" | "explain" | "learn" | "play";

// The two explaining steps play once per page load. After that, picking a song goes straight to the estimates.
let introSeen = false;

function typicalValues(report: Report): FeatureValues {
  const v: FeatureValues = {};
  for (const f of report.features) v[f.name] = f.kind === "number" ? Math.round(Number(f.typical)) : String(f.typical);
  return v;
}

function sameValues(a: FeatureValues, b: FeatureValues): boolean {
  return Object.keys(a).every((k) => (a[k] ?? null) === (b[k] ?? null));
}

function HeroNumber({ value, spin }: { value: number; spin?: boolean }) {
  // Whole streams only: the stored and the live prediction can differ in the last bit, which must not restart the count-up.
  const shown = useAnimatedNumber(Math.round(value), 380, true, spin ? 1e6 : undefined);
  const text = streams(shown);
  const unit = text.slice(-1);
  const hasUnit = /[KMB]/.test(unit);
  return (
    <span className="hero-num">
      {hasUnit ? text.slice(0, -1) : text}
      {hasUnit && <span className="hero-suffix">{unit}</span>}
    </span>
  );
}

function Readout({
  set,
  title,
  blurb,
  p,
  actual,
  hist,
  total,
  spin,
  pending,
  was,
}: {
  set: SetKey;
  title: string;
  blurb: string;
  p: SetPrediction | (Song["pred"]["A"] & { percentile?: number });
  actual: number | null;
  hist: number[];
  total: number;
  /** Count the big number up from a low value when this readout first appears. */
  spin?: boolean;
  /** The real count exists but is not shown yet. */
  pending?: boolean;
  /** The estimate for the unchanged song, once the song has been changed. */
  was?: number | null;
}) {
  const tone = set === "B" ? "green" : "frost";
  const miss = actual !== null ? missLabel(actual, p.streams) : null;
  return (
    <section className={`glass readout ${set === "B" ? "lit" : ""}`} aria-live="polite">
      <header>
        <h2 className="readout-title">
          <i className={`swatch ${set === "B" ? "b" : "a"}`} aria-hidden="true" />
          {title}
        </h2>
        <p className="readout-blurb">{blurb}</p>
      </header>
      <div className="readout-figure">
        <HeroNumber value={p.streams} spin={spin} />
        <span className="hero-unit">streams</span>
      </div>
      <p className="verdict">
        {pending ? null : was != null ? (
          <span className="verdict-move">
            {moved(was, p.streams)}
            <span className="verdict-context">was {streams(was)}</span>
          </span>
        ) : miss ? (
          <span className="is-real">
            <span className="actual-key" aria-hidden="true" />
            {miss.text.charAt(0).toUpperCase() + miss.text.slice(1)}
          </span>
        ) : "percentile" in p && p.percentile !== undefined ? (
          <span className="verdict-context">
            Higher than {pct(p.percentile)} of the {total} songs
          </span>
        ) : null}
      </p>
      <Meter tone={tone} pred={p.streams} lo={p.lo} hi={p.hi} actual={actual} hist={hist} />
      <p className="readout-range">
        Likely between <strong className="num">{streams(p.lo)}</strong> and <strong className="num">{streams(p.hi)}</strong>, right 8 times in 10.
      </p>
    </section>
  );
}

/** Shown in place of the right-hand estimate for a made-up song, until the person supplies reach as a what-if. */
function LockedReach({ onAdd }: { onAdd: () => void }) {
  return (
    <section className="glass readout locked">
      <h2 className="readout-title">
        <i className="swatch b" aria-hidden="true" />
        Plus platform reach
      </h2>
      <p className="locked-body">
        A song that is not out yet is on no playlists or charts, so this model has nothing to read. That is why this project estimates songs that are already hits
        and does not forecast new ones.
      </p>
      <button type="button" className="btn" onClick={onAdd}>
        Add reach as a what-if
      </button>
    </section>
  );
}

function BreakdownBars({ rows }: { rows: Breakdown[] }) {
  const span = Math.max(Math.log(2), ...rows.map((r) => Math.abs(Math.log(r.factor))));
  return (
    <div className="moves">
      {rows.map((r) => {
        const l = Math.log(r.factor);
        const w = (Math.abs(l) / span) * 50;
        const up = l >= 0;
        const flat = Math.abs(l) < Math.log(1.03);
        return (
          <div className="move" key={r.group}>
            <span className="move-label">{r.label}</span>
            <span className="move-track" aria-hidden="true">
              <span className="move-zero" />
              {!flat && <span className={`move-bar ${up ? "up" : "down"}`} style={up ? { left: "50%", width: `${w}%` } : { right: "50%", width: `${w}%` }} />}
            </span>
            <span className="move-value num">{flat ? "no change" : up ? `×${fixed(r.factor, r.factor >= 10 ? 0 : 1)}` : `÷${fixed(1 / r.factor, 1 / r.factor >= 10 ? 0 : 1)}`}</span>
          </div>
        );
      })}
    </div>
  );
}

type TrialKind = "sound" | "release" | "reach";

const TRIALS: { kind: TrialKind; label: string }[] = [
  { kind: "sound", label: "Give it another hit's sound" },
  { kind: "release", label: "Release it 10 years earlier" },
  { kind: "reach", label: "Give it a tenth of the reach" },
];

/** The picked song with one kind of input changed and everything else left alone. */
function trialValues(kind: TrialKind, base: FeatureValues, features: FeatureMeta[], donor: Song | null): FeatureValues {
  const next: FeatureValues = { ...base };
  for (const f of features) {
    const v = base[f.name];
    if (kind === "sound" && f.group === "audio" && donor) {
      // A real song's sound, so the changed song still looks like songs the models have seen.
      next[f.name] = donor.features[f.name] ?? null;
    } else if (kind === "release" && f.name === "released_year" && typeof v === "number") {
      next[f.name] = Math.max(f.min ?? 1930, v - 10);
    } else if (kind === "reach" && f.group !== "audio" && f.group !== "release" && typeof v === "number") {
      next[f.name] = Math.round(v / 10);
    }
  }
  return next;
}

/** How many times bigger or smaller, whichever way it went. */
function factorOf(before: number, after: number): number {
  const ratio = after / Math.max(before, 1);
  return ratio >= 1 ? ratio : 1 / ratio;
}

function moved(before: number, after: number): string {
  const ratio = after / Math.max(before, 1);
  const factor = ratio >= 1 ? ratio : 1 / ratio;
  if (factor < 1.1) return "Barely moved";
  return ratio >= 1 ? `${times(factor)} higher` : `${times(factor)} lower`;
}

const REACH_ORDER: { group: GroupKey; name: string }[] = [
  { group: "spotify", name: "Spotify" },
  { group: "apple", name: "Apple Music" },
  { group: "deezer", name: "Deezer" },
  { group: "shazam", name: "Shazam" },
];

export function Predict({ report, songs }: { report: Report; songs: Song[] }) {
  const metaByName = useMemo(() => Object.fromEntries(report.features.map((f) => [f.name, f])) as Record<string, FeatureMeta>, [report]);
  const hist = useMemo(() => meterHistogram(songs.map((s) => s.streams)), [songs]);
  const testSongs = useMemo(() => songs.filter((s) => s.split === "test"), [songs]);

  const [stage, setStage] = useState<Stage>("pick");
  const [song, setSong] = useState<Song | null>(null);
  const [values, setValues] = useState<FeatureValues>(() => typicalValues(report));
  const [reachOn, setReachOn] = useState(false);
  const [arrivals, setArrivals] = useState(0);
  const [revealed, setRevealed] = useState(true);
  const [pred, setPred] = useState<Prediction | null>(null);
  // The inputs the shown prediction was computed for, so a result is never paired with the wrong inputs.
  const [predFor, setPredFor] = useState<FeatureValues | null>(null);
  const [trial, setTrial] = useState<{ kind: TrialKind; donor: Song | null } | null>(null);
  const [failed, setFailed] = useState(false);
  const [guessing, setGuessing] = useState(false);
  const [pinned, setPinned] = useState(false);
  const seq = useRef(0);
  const duoRef = useRef<HTMLDivElement | null>(null);

  // When the two big numbers scroll out of view, keep a small copy pinned so the effect of a dial is always visible.
  const hasReadouts = stage === "play" && Boolean(pred ?? song);
  useEffect(() => {
    const el = duoRef.current;
    if (!el) {
      setPinned(false);
      return;
    }
    const io = new IntersectionObserver(([entry]) => setPinned(entry.intersectionRatio < 0.45 && entry.boundingClientRect.top < 200), {
      threshold: [0, 0.2, 0.45, 0.7, 1],
    });
    io.observe(el);
    return () => io.disconnect();
  }, [hasReadouts]);

  const edited = song !== null && !sameValues(values, song.features);
  // A made-up song has no playlist or chart counts until the person adds them as a what-if.
  const locked = song === null && !reachOn;

  useEffect(() => {
    if (stage === "pick") return;
    const mine = ++seq.current;
    const ctl = new AbortController();
    const timer = window.setTimeout(() => {
      predict(values, song?.id ?? null, ctl.signal)
        .then((p) => {
          if (mine === seq.current) {
            setPred(p);
            setPredFor(values);
            setFailed(false);
          }
        })
        .catch((e) => {
          if (e.name !== "AbortError" && mine === seq.current) setFailed(true);
        });
    }, 35);
    return () => {
      window.clearTimeout(timer);
      ctl.abort();
    };
  }, [values, song, stage]);

  // On arriving from the flow, the two estimates count up first and the real count follows.
  useEffect(() => {
    if (revealed) return;
    const timer = window.setTimeout(() => setRevealed(true), 1250);
    return () => window.clearTimeout(timer);
  }, [revealed, arrivals]);

  const shownA = pred?.A ?? song?.pred.A ?? null;
  const shownB = pred?.B ?? song?.pred.B ?? null;

  useEffect(() => {
    const heat = stage === "play" && pred ? (locked ? pred.A.percentile : pred.B.percentile) : 0.5;
    document.documentElement.style.setProperty("--heat", heat.toFixed(3));
    return () => {
      document.documentElement.style.setProperty("--heat", "0.5");
    };
  }, [pred, stage, locked]);

  const runTrial = (kind: TrialKind) => {
    if (!song) return;
    // The sound experiment borrows the sound of another real song, a new one on every click.
    const others = songs.filter((s) => s.id !== song.id);
    const donor = kind === "sound" ? others[Math.floor(Math.random() * others.length)] : null;
    setTrial({ kind, donor });
    setValues(trialValues(kind, song.features, report.features, donor));
  };
  const resetSong = () => {
    setTrial(null);
    if (song) setValues(song.features);
  };
  const pick = (s: Song) => {
    setTrial(null);
    setSong(s);
    setValues(s.features);
    setPred(null);
  };
  const randomHeldOut = () => {
    const pool = testSongs.filter((s) => s.id !== song?.id);
    return pool[Math.floor(Math.random() * pool.length)];
  };
  const arrive = () => {
    // Only a real song walks through both explaining steps, so only that counts as having seen them.
    if (song) introSeen = true;
    setStage("play");
    setArrivals((n) => n + 1);
    setRevealed(reducedMotion());
  };
  /** A song chosen in step 1. The first time it passes through the explainer; afterwards it goes straight to the estimates. */
  const choose = (s: Song, from?: HTMLElement | null) => {
    from?.style.setProperty("view-transition-name", "picked-cover");
    withTransition(() => {
      pick(s);
      if (introSeen) arrive();
      else setStage("explain");
    });
  };
  const own = () =>
    withTransition(() => {
      setSong(null);
      setValues(typicalValues(report));
      setPred(null);
      setReachOn(false);
      setRevealed(true);
      setStage("play");
    });
  const toPicker = () => withTransition(() => setStage("pick"));
  const toStage = (next: Stage) => () => withTransition(() => setStage(next));
  const set = (name: string, v: number | string) => {
    setTrial(null);
    setValues((prev) => ({ ...prev, [name]: v === "Unknown" ? null : v }));
  };

  const actual = song && !edited ? song.streams : null;
  const audioR2 = report.signal.sets.find((s) => s.key === "audio")?.r2.mean ?? 0;
  const num = (name: string) => (typeof values[name] === "number" ? (values[name] as number) : null);

  const audioNumeric = report.features.filter((f) => f.group === "audio" && f.kind === "number");
  const releaseFeatures = report.features.filter((f) => f.group === "release");

  if (stage === "pick") {
    return <Picker songs={songs} onPick={choose} onRandom={() => choose(randomHeldOut())} onOwn={own} />;
  }
  if (stage === "explain" && song) {
    return <Explainer report={report} song={song} onNext={toStage("learn")} onBack={toPicker} />;
  }
  if (stage === "learn") {
    return <Learned report={report} song={song} onShow={() => withTransition(arrive)} onBack={song ? toStage("explain") : undefined} onPick={toPicker} />;
  }

  const waiting = !revealed && actual !== null;
  const modelA = pred?.model.A ?? report.models.chosen.A;
  const modelB = pred?.model.B ?? report.models.chosen.B;
  const testA = report.test.results.A[report.models.chosen.A];
  const testB = report.test.results.B[report.models.chosen.B];

  return (
    <div className="predict stage">
      <h1 className="sr-only">The two estimates</h1>
      <Steps current={4} go={{ 1: toPicker, 2: song ? toStage("explain") : undefined, 3: toStage("learn") }} />

      <header className="now">
        <span className="now-cover">
          <Cover title={song?.track ?? "Your own song"} src={song?.cover ?? null} size={64} radius={12} />
        </span>
        <div className="now-text">
          <div className="now-title">{song ? song.track : "Your own song"}</div>
          <div className="now-artist">{song ? `${song.artists}, released ${monthName(song.month)} ${song.year}` : "Every slider below starts at the value of a typical hit."}</div>
        </div>
        <div className="now-actions">
          <button type="button" className="btn" onClick={toPicker}>
            Pick another song
          </button>
          <button type="button" className="btn" onClick={() => pick(randomHeldOut())}>
            Pick one for me
          </button>
        </div>
      </header>

      {failed && (
        <p className="callout" role="alert">
          <span className="callout-icon">!</span>
          <span>
            <strong>The prediction server did not answer.</strong> Check that <code>python run.py</code> is still running, then move any slider to try again.
          </span>
        </p>
      )}

      {song && (
        <p className="play-lead">Each model read this song’s columns and gave its own estimate of the hidden stream count. Neither one saw the real number.</p>
      )}

      {shownA && shownB && (
        <div className="duo" ref={duoRef}>
          <Readout
            key={`a${arrivals}`}
            set="A"
            title="The song alone"
            blurb={`Reads sound and release only. Made by ${modelA.toLowerCase()}, the best of five methods.`}
            p={shownA}
            actual={waiting ? null : actual}
            hist={hist}
            total={songs.length}
            spin={song !== null}
            pending={waiting}
            was={song && edited && predFor === values ? song.pred.A.streams : null}
          />
          {locked ? (
            <LockedReach onAdd={() => setReachOn(true)} />
          ) : (
            <Readout
              key={`b${arrivals}`}
              set="B"
              title="Plus platform reach"
              blurb={`Reads sound, release and reach. Made by ${modelB.toLowerCase()}, the best of five methods.`}
              p={shownB}
              actual={waiting ? null : actual}
              hist={hist}
              total={songs.length}
              spin={song !== null}
              pending={waiting}
              was={song && edited && predFor === values ? song.pred.B.streams : null}
            />
          )}
        </div>
      )}

      <div className="truth" aria-live="polite">
        {song === null ? (
          <>
            <p className="truth-main">A made-up song has no real count.</p>
            <p className="truth-note">
              The estimate assumes it is already a hit like the {songs.length} songs in the data.
              {reachOn && (
                <>
                  {" "}
                  <button type="button" className="linklike" onClick={() => setReachOn(false)}>
                    Remove the what-if reach
                  </button>
                </>
              )}
            </p>
          </>
        ) : edited && trial ? (
          <>
            <p className="truth-main">
              {trial.kind === "sound" && trial.donor && (
                <>
                  Its sound is now the sound of “{trial.donor.track}” by {trial.donor.artists}.
                </>
              )}
              {trial.kind === "release" && (
                <>
                  Its release year moved from {song.features.released_year} to {values.released_year}.
                </>
              )}
              {trial.kind === "reach" && <>Every playlist and chart count was divided by 10.</>}
            </p>
            <p className="truth-note">
              {!(pred && predFor === values) ? (
                <> </>
              ) : trial.kind === "sound" ? (
                factorOf(song.pred.A.streams, pred.A.streams) < 1.1 && factorOf(song.pred.B.streams, pred.B.streams) < 1.1 ? (
                  <>Neither estimate really moved, so how a song sounds is not what the models rely on.</>
                ) : (
                  <>The estimates shifted a little. Sound is still the weakest input: on its own it explains {fixed(Math.max(0, audioR2) * 100, 0)}% of the differences between songs.</>
                )
              ) : trial.kind === "release" ? (
                factorOf(song.pred.A.streams, pred.A.streams) >= 1.1 ? (
                  <>The song-alone estimate moved, so that model relies on release year: older songs have had more years to collect streams.</>
                ) : (
                  <>Little changed for this song. Across all songs, release year is what the song-alone model relies on most.</>
                )
              ) : factorOf(song.pred.B.streams, pred.B.streams) >= 1.1 ? (
                <>Only the green estimate moved, so only the green model relies on reach. The other model never reads playlists or charts.</>
              ) : (
                <>Little changed for this song. Only the green model reads playlists and charts.</>
              )}
            </p>
          </>
        ) : edited ? (
          <p className="truth-main">You changed this song, so its real count no longer applies.</p>
        ) : waiting ? null : (
          <div className="is-real">
            <p className="truth-main">
              <span className="actual-key" aria-hidden="true" />
              Real count <strong className="num truth-num">{streams(song.streams)}</strong> streams
            </p>
            <p className="truth-note">Counted in mid-2023. The models behind these estimates never trained on this song.</p>
          </div>
        )}
      </div>

      {song && (
        <div className="trialrow" role="group" aria-label="Change one thing">
          <span className="trialrow-label">What is each estimate relying on? Change one thing:</span>
          {TRIALS.map((t) => (
            <button
              key={t.kind}
              type="button"
              className={`btn trial-btn ${trial?.kind === t.kind && edited ? "is-on" : ""}`}
              aria-pressed={trial?.kind === t.kind && edited}
              onClick={() => runTrial(t.kind)}
            >
              {t.label}
            </button>
          ))}
          <button type="button" className="btn trial-reset" disabled={!edited} onClick={resetSong}>
            Reset
          </button>
        </div>
      )}

      <p className="score">
        <span>
          <strong>Across all {report.test.n} held-out songs:</strong> the song alone lands within 2× of the real count {pct(testA.within_2x)} of the time. With reach,{" "}
          {pct(testB.within_2x)}.
        </span>
      </p>

      <details className="glass more" open={song === null || undefined}>
        <summary>{song ? "Change any input yourself" : "Every input the models read"}</summary>
        <div className="more-panels">
          <section className="panel">
            <header className="panel-head">
              <h3 className="h3">Release</h3>
              <p className="panel-note">Older songs have had more years to collect streams.</p>
            </header>
            <div className="ctl-grid three">
              {releaseFeatures.map((f) => (
                <RangeControl key={f.name} meta={f} value={num(f.name)} onChange={(v) => set(f.name, v)} tone="frost" />
              ))}
            </div>

            <header className="panel-head gap">
              <h3 className="h3">Sound</h3>
              <p className="panel-note">
                These barely move either estimate. On its own, sound explains {fixed(Math.max(0, audioR2) * 100, 0)}% of the differences between songs.
              </p>
            </header>
            <div className="ctl-grid">
              {audioNumeric.map((f) => (
                <RangeControl key={f.name} meta={f} value={num(f.name)} onChange={(v) => set(f.name, v)} tone="frost" />
              ))}
            </div>
            <div className="ctl-grid keymode">
              <ChoiceControl meta={metaByName.key} value={(values.key as string | null) ?? null} onChange={(v) => set("key", v)} />
              <ChoiceControl meta={metaByName.mode} value={(values.mode as string | null) ?? "Major"} onChange={(v) => set("mode", v)} />
            </div>
          </section>

          <section className="panel">
            <header className="panel-head">
              <h3 className="h3">Reach</h3>
              <p className="panel-note">
                {locked
                  ? "Off for a made-up song: it is on no playlists or charts until it is out."
                  : "Playlists and charts the song is on. Only the green estimate reads these."}
              </p>
            </header>
            <div className={`reach ${locked ? "is-locked" : ""}`}>
              {REACH_ORDER.map(({ group, name }) => (
                <div className="reach-row" key={group}>
                  <div className="reach-name">{name}</div>
                  <div className="ctl-grid">
                    {report.features
                      .filter((f) => f.group === group)
                      .map((f) => (
                        <RangeControl
                          key={f.name}
                          meta={{ ...f, label: f.label.includes("playlists") ? "Playlists" : "Charts" }}
                          value={num(f.name)}
                          onChange={(v) => set(f.name, v)}
                          tone="green"
                          disabled={locked}
                        />
                      ))}
                  </div>
                </div>
              ))}
            </div>

            {pred && !locked && (
              <>
                <header className="panel-head gap">
                  <h3 className="h3">How far each group of inputs moved the green estimate</h3>
                  <p className="panel-note">Each bar swaps one group for its typical value.</p>
                </header>
                <BreakdownBars rows={pred.B.breakdown} />
              </>
            )}
          </section>
        </div>
        <div className="more-foot">
          <button type="button" className="btn" onClick={() => setGuessing(true)}>
            Beat the model: guess a song's streams yourself
          </button>
        </div>
      </details>

      {shownA && shownB && (
        <div className={`pin ${pinned ? "is-on" : ""}`} aria-hidden={!pinned}>
          <span className="pin-item">
            <i className="swatch a" />
            The song alone <strong className="num">{streams(shownA.streams)}</strong>
          </span>
          {!locked && (
            <span className="pin-item">
              <i className="swatch b" />
              Plus platform reach <strong className="num">{streams(shownB.streams)}</strong>
            </span>
          )}
        </div>
      )}

      {guessing && <Guess songs={testSongs} hist={hist} onClose={() => setGuessing(false)} onOpenSong={(s) => { pick(s); setGuessing(false); }} />}
    </div>
  );
}
