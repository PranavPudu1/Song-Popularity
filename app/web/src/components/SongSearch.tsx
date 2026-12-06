import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { Song } from "../lib/types";
import { fold, streams } from "../lib/format";
import { Cover } from "./Cover";

interface Indexed {
  song: Song;
  hay: string;
}

export function SongSearch({ songs, onPick, hideStreams }: { songs: Song[]; onPick: (song: Song) => void; hideStreams?: boolean }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const listId = useId();

  const index = useMemo<Indexed[]>(
    () =>
      [...songs]
        .sort((a, b) => b.streams - a.streams)
        .map((song) => ({ song, hay: fold(`${song.track} ${song.artists}`) })),
    [songs],
  );

  const results = useMemo(() => {
    const q = fold(query.trim());
    if (!q) return index.slice(0, 8).map((i) => i.song);
    const terms = q.split(/\s+/);
    return index.filter((i) => terms.every((t) => i.hay.includes(t))).slice(0, 8).map((i) => i.song);
  }, [index, query]);

  useEffect(() => setActive(0), [query]);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    return () => document.removeEventListener("mousedown", onDown);
  }, []);

  const pick = (song: Song) => {
    onPick(song);
    setQuery("");
    setOpen(false);
  };

  return (
    <div className="search" ref={boxRef}>
      <svg className="search-icon" viewBox="0 0 20 20" width="17" height="17" aria-hidden="true">
        <circle cx="8.6" cy="8.6" r="5.6" fill="none" stroke="currentColor" strokeWidth="1.9" />
        <path d="M13 13l4.2 4.2" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" />
      </svg>
      <input
        type="text"
        role="combobox"
        aria-expanded={open}
        aria-controls={listId}
        aria-autocomplete="list"
        aria-label="Search songs"
        placeholder={`Search ${songs.length} songs by title or artist`}
        value={query}
        onChange={(e) => {
          setQuery(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            setOpen(true);
            setActive((a) => Math.min(results.length - 1, a + 1));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setActive((a) => Math.max(0, a - 1));
          } else if (e.key === "Enter" && open && results[active]) {
            e.preventDefault();
            pick(results[active]);
          } else if (e.key === "Escape") {
            setOpen(false);
          }
        }}
      />
      {open && (
        <ul className="search-list glass" id={listId} role="listbox">
          {results.length === 0 && <li className="search-empty">No song matches “{query}”. Try an artist name.</li>}
          {results.map((s, i) => (
            <li
              key={s.id}
              role="option"
              aria-selected={i === active}
              className={i === active ? "is-active" : undefined}
              onMouseEnter={() => setActive(i)}
              onMouseDown={(e) => {
                e.preventDefault();
                pick(s);
              }}
            >
              <Cover title={s.track} src={s.cover} size={40} radius={7} />
              <span className="search-text">
                <span className="search-track">{s.track}</span>
                <span className="search-artist">
                  {s.artists}, {s.year}
                </span>
              </span>
              {!hideStreams && <span className="search-streams num">{streams(s.streams)}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
