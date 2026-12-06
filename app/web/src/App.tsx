import { useEffect, useState } from "react";
import { loadReport, loadSongs } from "./lib/api";
import type { Report, Song } from "./lib/types";
import { Predict } from "./tabs/Predict";

export function App() {
  const [report, setReport] = useState<Report | null>(null);
  const [songs, setSongs] = useState<Song[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([loadReport(), loadSongs()])
      .then(([r, s]) => {
        setReport(r);
        setSongs(s);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    document.title = "Song Popularity Predictor";
  }, []);

  return (
    <>
      <div className="room" aria-hidden="true">
        <div className="room-floor" />
        <div className="room-grain" />
      </div>
      <div className="shell">
        <header className="topbar">
          <div className="topbar-inner">
            <a className="brand" href="#" aria-label="Song Popularity Predictor, home">
              <span className="brand-mark" aria-hidden="true">
                <i style={{ height: 9 }} />
                <i style={{ height: 18 }} />
                <i style={{ height: 13 }} />
              </span>
              Song Popularity Predictor
            </a>
          </div>
        </header>

        <main>
          {error && (
            <div className="loading">
              <div className="glass card stack" style={{ maxWidth: 560 }}>
                <h1 className="h2">The app could not load its data</h1>
                <p className="body">
                  Start the server with <code>python run.py</code> from the <code>app</code> folder, then reload this page. ({error})
                </p>
              </div>
            </div>
          )}
          {!error && (!report || !songs) && <div className="loading">Loading 947 songs…</div>}
          {report && songs && (
            <>
              <Predict report={report} songs={songs} />
              <footer className="footer">
                <span>
                  {report.meta.group}, {report.meta.course}. Data: {report.meta.dataset.name}, {report.meta.dataset.source}.
                </span>
                <span>Models trained with scikit-learn {report.meta.versions["scikit-learn"]}. Not affiliated with Spotify.</span>
              </footer>
            </>
          )}
        </main>
      </div>
    </>
  );
}
