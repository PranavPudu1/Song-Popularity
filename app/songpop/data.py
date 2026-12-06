"""Load, clean, group and split the Spotify Most Streamed Songs data.

This follows Song_Popularity_Predictor.ipynb (sections 1 to 5) step for step, so the
cleaned table, the artist groups and the held-out test set are the same ones the
notebook used.
"""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE = 42
APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = APP_DIR / "data"
CSV_PATH = DATA_DIR / "Spotify Most Streamed Songs.csv"
KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/abdulszz/spotify-most-streamed-songs"

MIN_PLAUSIBLE_STREAMS = 1_000_000
MAX_GROUP_SHARE = 0.15

AUDIO_COLS = ["bpm", "danceability", "valence", "energy", "acousticness",
              "instrumentalness", "liveness", "speechiness"]
RELEASE_COLS = ["released_year", "released_month", "artist_count"]
PLATFORM_COLS = ["in_spotify_playlists", "in_spotify_charts", "in_apple_playlists", "in_apple_charts",
                 "in_deezer_playlists", "in_deezer_charts", "in_shazam_charts"]
CATEGORICAL_COLS = ["key", "mode"]
PCT_COLS = ["danceability", "valence", "energy", "acousticness", "instrumentalness", "liveness", "speechiness"]
VALID_KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def ensure_csv() -> Path:
    """Download the public Kaggle dataset if the CSV is not already on disk."""
    if CSV_PATH.exists():
        return CSV_PATH
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": "curl"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        CSV_PATH.write_bytes(zf.read(name))
    return CSV_PATH


def load_raw() -> pd.DataFrame:
    path = ensure_csv()
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def split_artists(s) -> list[str]:
    return [a.strip().lower() for a in re.split(r",|&", str(s)) if a.strip()]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the notebook's fixed cleaning rules. Returns the clean table and a log of what happened."""
    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"artist(s)_name": "artists"})
    df.columns = [c.replace("_%", "") for c in df.columns]
    df["raw_row"] = np.arange(len(df))

    log = {"steps": [{"step": "Raw rows", "rows": int(len(df)), "note": "As downloaded from Kaggle."}]}
    log["raw_shape"] = [int(raw.shape[0]), int(raw.shape[1])]
    log["raw_missing"] = {c: int(v) for c, v in raw.isna().sum().items() if v > 0}
    log["text_numeric"] = {}
    for c in ["streams", "in_deezer_playlists", "in_shazam_charts"]:
        bad = raw[c][pd.to_numeric(raw[c], errors="coerce").isna() & raw[c].notna()]
        log["text_numeric"][c] = int(len(bad))

    # Stream target: unparseable or implausibly small values are removed, never imputed.
    df["streams"] = pd.to_numeric(df["streams"].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    invalid_target = df["streams"].isna() | (df["streams"] < MIN_PLAUSIBLE_STREAMS)
    log["removed_invalid_target"] = [
        {"track_name": str(r.track_name), "artists": str(r.artists),
         "raw_streams": str(raw.loc[i, "streams"])[:40]}
        for i, r in df.loc[invalid_target].iterrows()
    ]
    df = df.loc[~invalid_target].copy()
    log["steps"].append({"step": "Invalid stream counts removed", "rows": int(len(df)),
                         "note": "One value was not a number; one was 2,762 streams in a list where every other song has over a million."})

    # Numeric strings with thousands separators.
    for c in ["in_deezer_playlists", "in_shazam_charts"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip().replace({"nan": np.nan}),
                              errors="coerce")

    df["release_date"] = pd.to_datetime(
        dict(year=df["released_year"], month=df["released_month"], day=df["released_day"]), errors="coerce")

    # Range checks: out-of-range values become missing and are imputed inside the model pipeline.
    range_issues = {}
    for c in PCT_COLS:
        bad = ~df[c].between(0, 100) & df[c].notna()
        range_issues[c] = int(bad.sum())
        df.loc[bad, c] = np.nan
    for c in PLATFORM_COLS:
        bad = (df[c] < 0) & df[c].notna()
        range_issues[c] = int(bad.sum())
        df.loc[bad, c] = np.nan
    bad = (df["bpm"] <= 0) & df["bpm"].notna()
    range_issues["bpm"] = int(bad.sum())
    df.loc[bad, "bpm"] = np.nan
    bad = ~df["released_month"].between(1, 12)
    range_issues["released_month"] = int(bad.sum())
    df.loc[bad, "released_month"] = np.nan
    log["range_issues"] = {k: v for k, v in range_issues.items() if v}

    df.loc[df["key"].notna() & ~df["key"].isin(VALID_KEYS), "key"] = np.nan

    # Duplicates: exact rows, then repeated (track, artist) pairs keeping the most-streamed copy.
    df = df.drop_duplicates(subset=[c for c in df.columns if c not in ("raw_row", "cover_url")])
    log["steps"].append({"step": "Exact duplicate rows removed", "rows": int(len(df)), "note": "None found."})
    df["_song_key"] = _norm(df["track_name"]) + " || " + _norm(df["artists"])
    dup_mask = df["_song_key"].duplicated(keep=False)
    log["duplicate_pairs"] = sorted({str(t) for t in df.loc[dup_mask, "track_name"]})
    df = df.sort_values("streams", ascending=False).drop_duplicates("_song_key", keep="first")
    log["steps"].append({"step": "Repeated songs removed", "rows": int(len(df)),
                         "note": "Four songs appeared twice; the copy with more streams was kept so a song cannot sit in two folds."})
    df = df.sort_index().reset_index(drop=True)

    log["missing_after"] = {c: int(v) for c, v in df[AUDIO_COLS + RELEASE_COLS + PLATFORM_COLS + CATEGORICAL_COLS]
                            .isna().sum().items() if v > 0}
    log["latest_release"] = str(df["release_date"].max().date())
    log["year_range"] = [int(df["released_year"].min()), int(df["released_year"].max())]
    return df, log


def add_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Artist groups for evaluation: songs that share an artist must not be split across folds."""
    df = df.copy()
    df["artist_list"] = df["artists"].apply(split_artists)

    parent: dict[str, str] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for artists in df["artist_list"]:
        for a in artists[1:]:
            union(artists[0], a)
        find(artists[0])

    df["component_group"] = df["artist_list"].apply(lambda al: find(al[0]))
    comp_sizes = df["component_group"].value_counts()
    counts = df["artist_list"].explode().value_counts()
    info = {
        "n_components": int(comp_sizes.size),
        "largest_component": int(comp_sizes.iloc[0]),
        "largest_component_share": float(comp_sizes.iloc[0] / len(df)),
        "n_individual_artists": int(counts.size),
    }
    if comp_sizes.iloc[0] / len(df) <= MAX_GROUP_SHARE:
        info["method"] = "connected components of shared artists"
        df["group"] = df["component_group"]
    else:
        # Fallback: each song joins the group of its most prolific credited artist
        # (ties go to the first-listed artist), so prolific artists never cross folds.
        info["method"] = "most prolific credited artist"
        df["group"] = df["artist_list"].apply(lambda al: max(al, key=lambda a: (counts[a], -al.index(a))))
    info["n_groups"] = int(df["group"].nunique())
    info["largest_groups"] = [{"group": g, "songs": int(n)} for g, n in df["group"].value_counts().head(8).items()]
    return df, info


def shared_artists(a: pd.DataFrame, b: pd.DataFrame) -> set:
    return set().union(*a["artist_list"]) & set().union(*b["artist_list"])


def songs_with_seen_artist(train: pd.DataFrame, other: pd.DataFrame) -> int:
    seen = set().union(*train["artist_list"])
    return int(other["artist_list"].apply(lambda al: any(a in seen for a in al)).sum())


def split_dev_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Hold out about 20% of artist groups as the final test set."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(gss.split(df, groups=df["group"]))
    dev = df.iloc[dev_idx].copy()
    test = df.iloc[test_idx].copy()
    dev["song_id"] = dev_idx
    test["song_id"] = test_idx
    dev = dev.reset_index(drop=True)
    test = test.reset_index(drop=True)
    info = {
        "n_dev": int(len(dev)), "n_test": int(len(test)),
        "groups_dev": int(dev["group"].nunique()), "groups_test": int(test["group"].nunique()),
        "groups_in_both": int(len(set(dev["group"]) & set(test["group"]))),
        "individual_artists_in_both": int(len(shared_artists(dev, test))),
        "test_songs_with_dev_artist": songs_with_seen_artist(dev, test),
    }
    return dev, test, info


def prepare():
    """Full data preparation. Returns (df, dev, test, info)."""
    raw = load_raw()
    df, clean_log = clean(raw)
    df, group_info = add_groups(df)
    dev, test, split_info = split_dev_test(df)
    return df, dev, test, {"cleaning": clean_log, "groups": group_info, "split": split_info}
