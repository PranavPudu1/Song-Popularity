"""Run the whole analysis once and write everything the app needs to artifacts/.

    python -m songpop.build

Order matters: models are compared and chosen with nested artist-grouped
cross-validation on the development set, and only after that is the held-out test
set scored, once.
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.inspection import permutation_importance

from . import data, modeling as M
from .names import display_artists, display_group, display_track

ART = data.APP_DIR / "artifacts"
PERIOD_BINS = [0, 1999, 2009, 2014, 2019, 2020, 2021, 2022, 2100]
PERIOD_LABELS = ["Before 2000", "2000–09", "2010–14", "2015–19", "2020", "2021", "2022", "2023"]

FEATURE_INFO = {
    "bpm": ("Tempo", "BPM", "Beats per minute.", "audio"),
    "danceability": ("Danceability", "%", "How suitable the track is for dancing.", "audio"),
    "valence": ("Valence", "%", "How positive the track sounds.", "audio"),
    "energy": ("Energy", "%", "Perceived intensity and activity.", "audio"),
    "acousticness": ("Acousticness", "%", "How acoustic the track is.", "audio"),
    "instrumentalness": ("Instrumentalness", "%", "How much of the track has no vocals.", "audio"),
    "liveness": ("Liveness", "%", "Likelihood it was recorded live.", "audio"),
    "speechiness": ("Speechiness", "%", "How much spoken word it contains.", "audio"),
    "key": ("Key", "", "Musical key. Missing for 94 songs, kept as its own 'Unknown' category.", "audio"),
    "mode": ("Mode", "", "Major or minor.", "audio"),
    "released_year": ("Release year", "", "Year the song came out.", "release"),
    "released_month": ("Release month", "", "Month the song came out.", "release"),
    "artist_count": ("Credited artists", "", "Number of artists on the track.", "release"),
    "in_spotify_playlists": ("Spotify playlists", "playlists", "Spotify playlists that include the song.", "spotify"),
    "in_spotify_charts": ("Spotify charts", "charts", "Spotify chart presence and rank.", "spotify"),
    "in_apple_playlists": ("Apple Music playlists", "playlists", "Apple Music playlists that include the song.", "apple"),
    "in_apple_charts": ("Apple Music charts", "charts", "Apple Music chart presence and rank.", "apple"),
    "in_deezer_playlists": ("Deezer playlists", "playlists", "Deezer playlists that include the song.", "deezer"),
    "in_deezer_charts": ("Deezer charts", "charts", "Deezer chart presence and rank.", "deezer"),
    "in_shazam_charts": ("Shazam charts", "charts", "Shazam chart presence and rank. Missing for 50 songs.", "shazam"),
}
GROUP_LABELS = {"audio": "Audio", "release": "Release", "spotify": "Spotify reach", "apple": "Apple Music reach",
                "deezer": "Deezer reach", "shazam": "Shazam reach"}

# Feature families for the ablation test (drop the whole family, see how much worse the model gets).
FAMILIES = {
    "Audio features": data.AUDIO_COLS + data.CATEGORICAL_COLS,
    "Release year": ["released_year"],
    "Release month": ["released_month"],
    "Number of artists": ["artist_count"],
    "All playlist counts": ["in_spotify_playlists", "in_apple_playlists", "in_deezer_playlists"],
    "All chart counts": ["in_spotify_charts", "in_apple_charts", "in_deezer_charts", "in_shazam_charts"],
    "Spotify reach": ["in_spotify_playlists", "in_spotify_charts"],
    "Apple Music reach": ["in_apple_playlists", "in_apple_charts"],
    "Deezer reach": ["in_deezer_playlists", "in_deezer_charts"],
    "Shazam reach": ["in_shazam_charts"],
}

# Numbers printed in the progress report (Colab run), for the side-by-side note in the app.
PROGRESS_REPORT = {
    "A": {"Mean baseline": [1.084, -0.005], "Linear regression": [1.057, 0.046], "Ridge": [1.049, 0.060],
          "Random forest": [0.772, 0.486], "Gradient boosting": [0.758, 0.506]},
    "B": {"Mean baseline": [1.084, -0.005], "Linear regression": [0.600, 0.685], "Ridge": [0.601, 0.685],
          "Random forest": [0.512, 0.772], "Gradient boosting": [0.498, 0.785]},
}


def _clean_json(o):
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (np.isnan(o) or np.isinf(o)) else float(o)
    if isinstance(o, np.ndarray):
        return _clean_json(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _subset(fs: dict, drop: list[str]) -> dict:
    return {**fs, "numeric": [c for c in fs["numeric"] if c not in drop],
            "log_numeric": [c for c in fs["log_numeric"] if c not in drop],
            "categorical": [c for c in fs["categorical"] if c not in drop]}


def _box(values) -> dict:
    v = np.asarray(values, dtype=float)
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": int(len(v)), "q1": float(q1), "median": float(med), "q3": float(q3),
            "p10": float(np.quantile(v, 0.1)), "p90": float(np.quantile(v, 0.9)), "mean": float(v.mean())}


def _bias(resid: np.ndarray, label: str) -> dict:
    t = stats.ttest_1samp(resid, 0) if len(resid) > 2 else None
    return {"subgroup": label, "n": int(len(resid)), "mean_residual_log": float(resid.mean()),
            "factor": float(np.exp(resid.mean())), "share_under": float((resid > 0).mean()),
            "p_value": float(t.pvalue) if t is not None else None}


def fit_range(pred_log: np.ndarray, resid: np.ndarray, n_bins: int = 4) -> dict:
    """80% range from out-of-fold residuals, allowed to vary with the predicted level."""
    order = np.argsort(pred_log)
    xs, lo, hi = [], [], []
    for chunk in np.array_split(order, n_bins):
        xs.append(float(np.median(pred_log[chunk])))
        lo.append(float(np.quantile(resid[chunk], 0.10)))
        hi.append(float(np.quantile(resid[chunk], 0.90)))
    return {"x": xs, "lo": lo, "hi": hi,
            "global_lo": float(np.quantile(resid, 0.10)), "global_hi": float(np.quantile(resid, 0.90))}


def apply_range(rng: dict, pred_log) -> tuple[np.ndarray, np.ndarray]:
    pred_log = np.asarray(pred_log, dtype=float)
    lo = pred_log + np.interp(pred_log, rng["x"], rng["lo"])
    hi = pred_log + np.interp(pred_log, rng["x"], rng["hi"])
    return np.clip(lo, 0, None), np.clip(hi, 0, None)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    t0 = time.time()
    ART.mkdir(exist_ok=True)

    df, dev, test, info = data.prepare()
    steps = [s["rows"] for s in info["cleaning"]["steps"]]
    assert steps == [953, 951, 951, 947], steps
    assert (info["split"]["n_dev"], info["split"]["n_test"]) == (766, 181), info["split"]
    assert info["split"]["groups_in_both"] == 0
    print(f"Data: {steps} rows, {info['groups']['n_groups']} artist groups, "
          f"{len(dev)} development / {len(test)} test")

    y_dev = np.log1p(dev["streams"].values)
    y_test = np.log1p(test["streams"].values)
    groups_dev = dev["group"].values
    folds = M.outer_folds(dev)
    fold_of = np.empty(len(dev), dtype=int)
    for k, (_, va) in enumerate(folds):
        fold_of[va] = k
    fold_overlap = [{"fold": k, "n_train": int(len(tr)), "n_val": int(len(va)),
                     "shared_groups": int(len(set(groups_dev[tr]) & set(groups_dev[va]))),
                     "val_songs_with_train_artist": data.songs_with_seen_artist(dev.iloc[tr], dev.iloc[va])}
                    for k, (tr, va) in enumerate(folds)]

    # 1. Nested artist-grouped cross-validation -------------------------------------------------
    cv = {}
    for fs_key, fs in M.ALL_SETS.items():
        for name in M.MODEL_ORDER:
            cv[(fs_key, name)] = M.nested_cv(dev, fs, name, folds)
            s = M.summarize(cv[(fs_key, name)]["fold_metrics"])
            print(f"  CV {fs_key:8s} {name:18s} RMSE {s['rmse_log']['mean']:.3f} ± {s['rmse_log']['sd']:.3f}"
                  f"   R² {s['r2_log']['mean']:.3f}   [{time.time() - t0:4.0f}s]")
    cv_summary = {fs_key: {name: M.summarize(cv[(fs_key, name)]["fold_metrics"]) for name in M.MODEL_ORDER}
                  for fs_key in M.ALL_SETS}

    # 2. Choose the demo model per feature set by cross-validated RMSE (test set still unopened) --
    chosen = {fs_key: min(M.MODEL_ORDER, key=lambda n: cv_summary[fs_key][n]["rmse_log"]["mean"])
              for fs_key in M.FEATURE_SETS}
    print("Chosen by CV:", chosen)

    # 3. Final fit on all development songs, then the one-time test evaluation -------------------
    final, test_results = {}, {}
    for fs_key, fs in M.FEATURE_SETS.items():
        cols = M.input_columns(fs)
        for name in M.MODEL_ORDER:
            est, params, inner = M.fit_model(M.make_model(fs, name), dev[cols], y_dev, groups_dev)
            pred = M.predict_log(est, test[cols])
            final[(fs_key, name)] = {"estimator": est, "params": params, "inner_cv_rmse": inner, "test_pred": pred}
            test_results.setdefault(fs_key, {})[name] = {**M.metrics(y_test, pred), "params": params}
            m = test_results[fs_key][name]
            print(f"  TEST {fs_key} {name:18s} RMSE {m['rmse_log']:.3f}  R² {m['r2_log']:.3f}  "
                  f"MAE {m['mae_streams'] / 1e6:.0f}M  within 2× {m['within_2x']:.0%}")

    beats_baseline = {}
    for fs_key in M.FEATURE_SETS:
        best, base = test_results[fs_key][chosen[fs_key]], test_results[fs_key]["Linear regression"]
        beats_baseline[fs_key] = {
            "mse": best["mse_log"] < base["mse_log"], "mae": best["mae_log"] < base["mae_log"],
            "r2": best["r2_log"] > base["r2_log"], "pearson": best["pearson_log"] > base["pearson_log"]}

    # 4. Leak-free prediction for every song, and the 80% range ---------------------------------
    ranges, leakfree = {}, {}
    for fs_key in M.FEATURE_SETS:
        oof = cv[(fs_key, chosen[fs_key])]["oof"]
        rng = fit_range(oof, y_dev - oof)
        test_pred = final[(fs_key, chosen[fs_key])]["test_pred"]
        lo_t, hi_t = apply_range(rng, test_pred)
        lo_d, hi_d = apply_range(rng, oof)
        rng["coverage_test"] = float(np.mean((y_test >= lo_t) & (y_test <= hi_t)))
        rng["coverage_dev"] = float(np.mean((y_dev >= lo_d) & (y_dev <= hi_d)))
        rng["median_width_factor_test"] = float(np.exp(np.median(hi_t - lo_t)))
        ranges[fs_key] = rng
        leakfree[fs_key] = {"dev": oof, "dev_lo": lo_d, "dev_hi": hi_d,
                            "test": test_pred, "test_lo": lo_t, "test_hi": hi_t}
        print(f"  Range {fs_key}: 80% range held the truth for {rng['coverage_test']:.0%} of test songs "
              f"(typical width ×{rng['median_width_factor_test']:.1f})")

    # 5. Feature ranking -----------------------------------------------------------------------
    ranking = {}
    for fs_key, fs in M.FEATURE_SETS.items():
        name, params = chosen[fs_key], final[(fs_key, chosen[fs_key])]["params"]
        cols = M.input_columns(fs)
        fams = [(fam, [c for c in fam_cols if c in cols]) for fam, fam_cols in FAMILIES.items()]
        fams = [(fam, fc) for fam, fc in fams if fc and len(fc) < len(cols)]
        drops = [[]] + [[c] for c in cols] + [fc for _, fc in fams]
        scores = Parallel(n_jobs=-1)(delayed(M.cv_rmse_fixed)(dev, _subset(fs, d), name, params, folds) for d in drops)
        base = scores[0]
        single = [{"feature": c, "label": FEATURE_INFO[c][0], "group": FEATURE_INFO[c][3],
                   "rmse_without": s, "rmse_increase": s - base} for c, s in zip(cols, scores[1:1 + len(cols)])]
        family = [{"family": fam, "n_features": len(fc), "rmse_without": s, "rmse_increase": s - base}
                  for (fam, fc), s in zip(fams, scores[1 + len(cols):])]
        perm = np.zeros(len(cols))
        for k, (_, va) in enumerate(folds):
            est = cv[(fs_key, name)]["estimators"][k]
            r = permutation_importance(est, dev[cols].iloc[va], y_dev[va], n_repeats=20,
                                       scoring="neg_root_mean_squared_error", random_state=data.RANDOM_STATE)
            perm += r.importances_mean / len(folds)
        permutation = [{"feature": c, "label": FEATURE_INFO[c][0], "group": FEATURE_INFO[c][3],
                        "rmse_increase": float(v)} for c, v in zip(cols, perm)]
        ranking[fs_key] = {"model": name, "baseline_rmse": base,
                           "ablation": sorted(single, key=lambda d: -d["rmse_increase"]),
                           "ablation_family": sorted(family, key=lambda d: -d["rmse_increase"]),
                           "permutation": sorted(permutation, key=lambda d: -d["rmse_increase"])}
        print(f"  Ranking {fs_key}: top by ablation = "
              f"{[d['label'] for d in ranking[fs_key]['ablation'][:3]]}")

    # 6. Songs table ---------------------------------------------------------------------------
    songs = []
    frames = [("dev", dev), ("test", test)]
    for split, frame in frames:
        for i, row in frame.iterrows():
            feats = {}
            for c in data.AUDIO_COLS + data.RELEASE_COLS + data.PLATFORM_COLS:
                feats[c] = None if pd.isna(row[c]) else (int(row[c]) if float(row[c]).is_integer() else float(row[c]))
            feats["key"] = None if pd.isna(row["key"]) else str(row["key"])
            feats["mode"] = str(row["mode"])
            cover = str(row.get("cover_url", "") or "")
            rec = {
                "id": int(row["song_id"]),
                "track": display_track(row["track_name"]), "artists": display_artists(row["artists"]),
                "year": int(row["released_year"]), "month": int(row["released_month"]),
                "day": int(row["released_day"]),
                "streams": float(row["streams"]), "split": split,
                "fold": int(fold_of[i]) if split == "dev" else None,
                "group": display_group(row["group"], row["artists"]), "group_key": row["group"],
                "cover": cover if cover.startswith("http") else None,
                "features": feats, "pred": {},
            }
            for fs_key in M.FEATURE_SETS:
                lf = leakfree[fs_key]
                rec["pred"][fs_key] = {"streams": float(np.expm1(lf[split][i])),
                                       "lo": float(np.expm1(lf[f"{split}_lo"][i])),
                                       "hi": float(np.expm1(lf[f"{split}_hi"][i]))}
            songs.append(rec)
    songs.sort(key=lambda s: s["id"])
    assert len(songs) == 947 and all(s["pred"]["B"]["streams"] >= 0 for s in songs)

    # Honesty check on the grouping. Groups are built from the artist text as it appears in the
    # file, and a few names were damaged in two different ways, so one real artist can be two groups.
    part = lambda s: "Held-out test" if s["split"] == "test" else f"Fold {s['fold'] + 1}"
    by_key, by_name = {}, {}
    for s in songs:
        by_key.setdefault(s["group_key"], set()).add(part(s))
        by_name.setdefault(s["group"], []).append(s)
    assert all(len(p) == 1 for p in by_key.values()), "a group crosses a split"
    damaged_splits = [{"artist": name, "songs": len(rows), "partitions": sorted({part(s) for s in rows}),
                       "crosses_test": len({s["split"] for s in rows}) > 1}
                      for name, rows in sorted(by_name.items()) if len({part(s) for s in rows}) > 1]
    info["groups"]["damaged_name_splits"] = damaged_splits
    print("  Artists split into two groups by damaged names:", [(d["artist"], d["songs"], d["partitions"]) for d in damaged_splits])

    # 7. Analysis tables -----------------------------------------------------------------------
    all_true = {s["id"]: np.log1p(s["streams"]) for s in songs}
    resid_all = {fs_key: {s["id"]: all_true[s["id"]] - np.log1p(s["pred"][fs_key]["streams"]) for s in songs}
                 for fs_key in M.FEATURE_SETS}

    def song_row(s, fs_keys=("A", "B")):
        out = {"id": s["id"], "track": s["track"], "artists": s["artists"], "year": s["year"],
               "split": s["split"], "streams": s["streams"]}
        for k in fs_keys:
            out[f"pred_{k}"] = s["pred"][k]["streams"]
            out[f"ratio_{k}"] = s["streams"] / max(s["pred"][k]["streams"], 1.0)
        return out

    by_streams = sorted(songs, key=lambda s: -s["streams"])
    biggest_hits = [song_row(s) for s in by_streams[:12]]
    largest_errors = {fs_key: [song_row(s) for s in sorted(songs, key=lambda s: -abs(resid_all[fs_key][s["id"]]))[:12]]
                      for fs_key in M.FEATURE_SETS}

    bias, boxes = {}, {}
    periods_dev = pd.cut(dev["released_year"], bins=PERIOD_BINS, labels=PERIOD_LABELS)
    for fs_key in M.FEATURE_SETS:
        oof = leakfree[fs_key]["dev"]
        r = y_dev - oof
        rt = y_test - leakfree[fs_key]["test"]
        yr, yrt = dev["released_year"].values, test["released_year"].values
        bias[fs_key] = {
            "cv": [_bias(r[y_dev >= np.quantile(y_dev, 0.90)], "Biggest hits: top 10% by actual streams"),
                   _bias(r[y_dev >= np.quantile(y_dev, 0.95)], "Biggest hits: top 5% by actual streams"),
                   _bias(r[yr >= 2023], "Recent releases: 2023"),
                   _bias(r[yr >= 2022], "Recent releases: 2022 and 2023"),
                   _bias(r, "All songs")],
            "test": [_bias(rt[y_test >= np.quantile(y_test, 0.90)], "Biggest hits: top 10% by actual streams"),
                     _bias(rt[yrt >= 2023], "Recent releases: 2023"),
                     _bias(rt, "All songs")],
        }
        deciles = pd.qcut(y_dev, 10, labels=False)
        boxes[fs_key] = {
            "by_decile": [{"decile": int(d + 1), **_box(r[deciles == d]),
                           "median_streams": float(np.expm1(np.median(y_dev[deciles == d])))} for d in range(10)],
            "by_period": [{"period": p, **_box(r[(periods_dev == p).values])} for p in PERIOD_LABELS],
        }

    # 8. Data description ----------------------------------------------------------------------
    streams_dev = dev["streams"].values
    log10_dev = np.log10(streams_dev)
    raw_counts, raw_edges = np.histogram(streams_dev / 1e6, bins=40)
    log_counts, log_edges = np.histogram(log10_dev, bins=40)
    num_cols = data.AUDIO_COLS + data.RELEASE_COLS + data.PLATFORM_COLS
    corr_df = dev[num_cols].copy()
    corr_df["log_streams"] = y_dev
    corr = corr_df.corr(method="spearman")
    plat = corr.loc[data.PLATFORM_COLS, data.PLATFORM_COLS].values[np.triu_indices(len(data.PLATFORM_COLS), 1)]
    period_tbl = dev.groupby(periods_dev, observed=False)["streams"].agg(["count", "median"])
    year_counts = df["released_year"].value_counts().sort_index()
    eda = {
        "hist_raw": {"edges": raw_edges, "counts": raw_counts, "unit": "millions of streams"},
        "hist_log10": {"edges": log_edges, "counts": log_counts},
        "skew_raw": float(stats.skew(streams_dev)), "skew_log": float(stats.skew(y_dev)),
        "streams_min": float(df["streams"].min()), "streams_max": float(df["streams"].max()),
        "streams_median": float(df["streams"].median()),
        "corr_with_target": sorted(
            [{"feature": c, "label": FEATURE_INFO[c][0], "group": FEATURE_INFO[c][3],
              "spearman": float(corr.loc[c, "log_streams"])} for c in num_cols], key=lambda d: d["spearman"]),
        "corr_matrix": {"features": num_cols + ["log_streams"],
                        "labels": [FEATURE_INFO[c][0] for c in num_cols] + ["Streams (log)"],
                        "values": corr.values},
        "platform_pairwise": {"min": float(plat.min()), "median": float(np.median(plat)), "max": float(plat.max())},
        "by_period": [{"period": p, "n": int(period_tbl.loc[p, "count"]),
                       "median_streams": float(period_tbl.loc[p, "median"])} for p in PERIOD_LABELS],
        "year_counts": [{"year": int(y), "n": int(n)} for y, n in year_counts.items()],
        "cover_missing": int(sum(1 for s in songs if s["cover"] is None)),
    }

    # 9. Input metadata for the predictor ------------------------------------------------------
    typical, features_meta = {}, []
    for c, (label, unit, desc, grp) in FEATURE_INFO.items():
        if c in ("key", "mode"):
            typical[c] = str(dev[c].mode(dropna=True).iloc[0])
            options = (data.VALID_KEYS + ["Unknown"]) if c == "key" else ["Major", "Minor"]
            if c == "key":
                options = [k for k in options if k == "Unknown" or (df["key"] == k).any()]
            features_meta.append({"name": c, "label": label, "unit": unit, "description": desc, "group": grp,
                                  "kind": "choice", "options": options, "typical": typical[c]})
            continue
        col = df[c].dropna()
        typical[c] = float(dev[c].median())
        features_meta.append({
            "name": c, "label": label, "unit": unit, "description": desc, "group": grp, "kind": "number",
            "scale": "log" if c in data.PLATFORM_COLS else "linear",
            "min": float(col.min()), "max": float(col.max()), "typical": typical[c],
            "p10": float(col.quantile(0.10)), "p90": float(col.quantile(0.90)),
            "set": "A" if c not in data.PLATFORM_COLS else "B",
        })

    # 10. Assemble and save --------------------------------------------------------------------
    def cv_block(fs_key):
        return {name: {**cv_summary[fs_key][name], "fold_params": cv[(fs_key, name)]["fold_params"]}
                for name in M.MODEL_ORDER}

    signal_model = chosen["B"]
    signal = [{"key": k, "label": M.ALL_SETS[k]["label"] if k in M.SIGNAL_SETS else
               ("Audio + release" if k == "A" else "Everything"),
               "detail": M.ALL_SETS[k]["long"], "n_features": len(M.input_columns(M.ALL_SETS[k])),
               "r2": cv_summary[k][signal_model]["r2_log"], "rmse": cv_summary[k][signal_model]["rmse_log"],
               "within_2x": cv_summary[k][signal_model]["within_2x"],
               "best_model": min(M.MODEL_ORDER, key=lambda n, k=k: cv_summary[k][n]["rmse_log"]["mean"])}
              for k in ["audio", "release", "A", "platform", "B"]]

    report = {
        "meta": {
            "title": "Song Popularity Predictor", "group": "Machine Learners",
            "course": "I320D Applied Machine Learning with Python",
            "members": ["Aakanksha Mahajan", "Pranav Pudu", "Saanvika Katakam", "Sai Preetam Earanti"],
            "dataset": {"name": "Spotify Most Streamed Songs", "source": "Kaggle (abdulszz/spotify-most-streamed-songs)",
                        "url": "https://www.kaggle.com/datasets/abdulszz/spotify-most-streamed-songs"},
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
            "random_state": data.RANDOM_STATE,
        },
        "data": {**info, "eda": eda, "fold_overlap": fold_overlap,
                 "n_songs": int(len(df)), "n_columns_raw": info["cleaning"]["raw_shape"][1]},
        "features": features_meta, "typical": typical, "group_labels": GROUP_LABELS,
        "feature_sets": {k: {"label": v["label"], "long": v["long"], "columns": M.input_columns(v)}
                         for k, v in M.ALL_SETS.items()},
        "models": {"order": M.MODEL_ORDER, "chosen": chosen,
                   "grids": {k: {p.replace("model__", ""): [("None" if x is None else x) for x in v]
                                 for p, v in g.items()} for k, g in M.PARAM_GRIDS.items()},
                   "final_params": {fs_key: {name: final[(fs_key, name)]["params"] for name in M.MODEL_ORDER}
                                    for fs_key in M.FEATURE_SETS}},
        "cv": {fs_key: cv_block(fs_key) for fs_key in M.ALL_SETS},
        "signal": {"model": signal_model, "sets": signal},
        "test": {"results": test_results, "beats_linear_baseline": beats_baseline, "n": int(len(test))},
        "ranges": ranges,
        "ranking": ranking,
        "bias": bias, "residual_boxes": boxes,
        "biggest_hits": biggest_hits, "largest_errors": largest_errors,
        "progress_report": PROGRESS_REPORT,
    }

    (ART / "report.json").write_text(json.dumps(_clean_json(report), ensure_ascii=False, separators=(",", ":")))
    (ART / "songs.json").write_text(json.dumps(_clean_json(songs), ensure_ascii=False, separators=(",", ":")))
    bundle = {"sklearn_version": sklearn.__version__, "chosen": chosen, "ranges": ranges, "typical": typical,
              "models": {fs_key: {"name": chosen[fs_key], "params": final[(fs_key, chosen[fs_key])]["params"],
                                  "final": final[(fs_key, chosen[fs_key])]["estimator"],
                                  "folds": cv[(fs_key, chosen[fs_key])]["estimators"]}
                         for fs_key in M.FEATURE_SETS}}
    joblib.dump(bundle, ART / "models.joblib", compress=3)
    for f in ["report.json", "songs.json", "models.joblib"]:
        print(f"  wrote artifacts/{f}  ({(ART / f).stat().st_size / 1024:.0f} KB)")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
