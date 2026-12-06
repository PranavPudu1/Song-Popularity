"""FastAPI server: serves the built interface and answers prediction requests with the
real scikit-learn models saved by `python -m songpop.build`.

    uvicorn songpop.serve:app --port 8000
"""
from __future__ import annotations

import bisect
import json
import math
import warnings
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from threadpoolctl import threadpool_limits

from . import data, modeling as M
from .build import ART, apply_range

DIST = data.APP_DIR / "web" / "dist"
GROUPS_BY_SET = {"A": ["audio", "release"], "B": ["audio", "release", "spotify", "apple", "deezer", "shazam"]}


class Features(BaseModel):
    bpm: Optional[float] = Field(None, ge=30, le=260)
    danceability: Optional[float] = Field(None, ge=0, le=100)
    valence: Optional[float] = Field(None, ge=0, le=100)
    energy: Optional[float] = Field(None, ge=0, le=100)
    acousticness: Optional[float] = Field(None, ge=0, le=100)
    instrumentalness: Optional[float] = Field(None, ge=0, le=100)
    liveness: Optional[float] = Field(None, ge=0, le=100)
    speechiness: Optional[float] = Field(None, ge=0, le=100)
    key: Optional[str] = None
    mode: Literal["Major", "Minor"] = "Major"
    released_year: int = Field(..., ge=1900, le=2030)
    released_month: int = Field(..., ge=1, le=12)
    artist_count: int = Field(1, ge=1, le=12)
    in_spotify_playlists: Optional[float] = Field(None, ge=0, le=1_000_000)
    in_spotify_charts: Optional[float] = Field(None, ge=0, le=10_000)
    in_apple_playlists: Optional[float] = Field(None, ge=0, le=100_000)
    in_apple_charts: Optional[float] = Field(None, ge=0, le=10_000)
    in_deezer_playlists: Optional[float] = Field(None, ge=0, le=1_000_000)
    in_deezer_charts: Optional[float] = Field(None, ge=0, le=10_000)
    in_shazam_charts: Optional[float] = Field(None, ge=0, le=100_000)


class PredictRequest(BaseModel):
    features: Features
    song_id: Optional[int] = None


class State:
    report: dict
    songs: list
    songs_by_id: dict
    report_bytes: bytes
    songs_bytes: bytes
    bundle: dict
    sorted_log_streams: list
    by_streams: list
    group_cols: dict


S = State()
# One thread answers a single-song prediction about 8x faster than ten do (see songpop/__init__.py).
_THREADS = threadpool_limits(limits=1, user_api="openmp")


def _refit(report: dict, songs: list) -> dict:
    """Rebuild the models from stored hyperparameters when the saved file cannot be loaded."""
    _, dev, _, _ = data.prepare()
    y = np.log1p(dev["streams"].values)
    fold_of = {s["id"]: s["fold"] for s in songs if s["split"] == "dev"}
    folds = dev["song_id"].map(fold_of).values
    models = {}
    for fs_key, fs in M.FEATURE_SETS.items():
        name = report["models"]["chosen"][fs_key]
        params = {k: (None if v == "None" else v) for k, v in report["models"]["final_params"][fs_key][name].items()}
        cols = M.input_columns(fs)
        models[fs_key] = {
            "name": name, "params": params,
            "final": M.make_pipeline(fs, name, params).fit(dev[cols], y),
            "folds": [M.make_pipeline(fs, name, params).fit(dev[cols][folds != k], y[folds != k]) for k in range(5)],
        }
    return {"models": models, "ranges": report["ranges"], "typical": report["typical"], "refit": True}


def load() -> None:
    S.report_bytes = (ART / "report.json").read_bytes()
    S.songs_bytes = (ART / "songs.json").read_bytes()
    S.report = json.loads(S.report_bytes)
    S.songs = json.loads(S.songs_bytes)
    S.songs_by_id = {s["id"]: s for s in S.songs}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # a version-mismatch warning means: do not trust the pickle
            S.bundle = joblib.load(ART / "models.joblib")
    except Exception as exc:  # noqa: BLE001
        print(f"Saved models could not be loaded ({type(exc).__name__}); refitting from stored settings.")
        S.bundle = _refit(S.report, S.songs)
    S.by_streams = sorted(S.songs, key=lambda s: s["streams"])
    S.sorted_log_streams = [math.log1p(s["streams"]) for s in S.by_streams]
    S.group_cols = {}
    for f in S.report["features"]:
        S.group_cols.setdefault(f["group"], []).append(f["name"])


def _row(values: dict) -> dict:
    row = dict(values)
    row["key"] = np.nan if row.get("key") in (None, "", "Unknown") else row["key"]
    for k, v in row.items():
        if v is None:
            row[k] = np.nan
    return row


def _predict(fs_key: str, rows: list[dict], song: dict | None) -> np.ndarray:
    entry = S.bundle["models"][fs_key]
    est = entry["folds"][song["fold"]] if song and song["split"] == "dev" else entry["final"]
    cols = M.input_columns(M.FEATURE_SETS[fs_key])
    X = pd.DataFrame(rows)[cols]
    for c in cols:
        if c not in ("key", "mode"):
            X[c] = pd.to_numeric(X[c], errors="coerce")
    X["key"] = X["key"].astype(object)
    return M.predict_log(est, X)


def _percentile(pred_log: float) -> float:
    return bisect.bisect_left(S.sorted_log_streams, pred_log) / len(S.sorted_log_streams)


def _nearest(pred_log: float, exclude: int | None, n: int = 3) -> list[dict]:
    i = bisect.bisect_left(S.sorted_log_streams, pred_log)
    lo, hi = max(0, i - 6), min(len(S.by_streams), i + 6)
    cands = [(abs(S.sorted_log_streams[j] - pred_log), S.by_streams[j]) for j in range(lo, hi)
             if S.by_streams[j]["id"] != exclude]
    cands.sort(key=lambda t: t[0])
    return [{"id": s["id"], "track": s["track"], "artists": s["artists"], "streams": s["streams"],
             "cover": s["cover"]} for _, s in cands[:n]]


app = FastAPI(title="Song Popularity Predictor", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
app.add_middleware(GZipMiddleware, minimum_size=2000)
load()


@app.get("/api/health")
def health():
    return {"ok": True, "songs": len(S.songs), "models": {k: v["name"] for k, v in S.bundle["models"].items()},
            "refit": bool(S.bundle.get("refit", False))}


@app.get("/api/report")
def report():
    return Response(S.report_bytes, media_type="application/json")


@app.get("/api/songs")
def songs():
    return Response(S.songs_bytes, media_type="application/json")


@app.post("/api/predict")
def predict(req: PredictRequest):
    song = None
    if req.song_id is not None:
        song = S.songs_by_id.get(req.song_id)
        if song is None:
            raise HTTPException(status_code=404, detail="Unknown song_id")
    base = _row(req.features.model_dump())
    typical = S.bundle["typical"]
    out = {"model": {}, "source": "fold" if song and song["split"] == "dev" else "final"}
    for fs_key in ("A", "B"):
        groups = GROUPS_BY_SET[fs_key]
        rows = [base]
        for g in groups:
            alt = dict(base)
            for c in S.group_cols[g]:
                alt[c] = np.nan if (c == "key" and typical[c] == "Unknown") else typical[c]
            rows.append(alt)
        logs = _predict(fs_key, rows, song)
        p = float(logs[0])
        lo, hi = apply_range(S.bundle["ranges"][fs_key], np.array([p]))
        out[fs_key] = {
            "streams": float(np.expm1(p)), "lo": float(np.expm1(lo[0])), "hi": float(np.expm1(hi[0])),
            "percentile": _percentile(p),
            "breakdown": [{"group": g, "label": S.report["group_labels"][g], "factor": float(np.exp(p - float(logs[i + 1])))}
                          for i, g in enumerate(groups)],
        }
        out["model"][fs_key] = S.bundle["models"][fs_key]["name"]
        if fs_key == "B":
            out["nearest"] = _nearest(p, req.song_id)
    return out


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = (DIST / path).resolve()
        if path and target.is_file() and DIST.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(DIST / "index.html")
