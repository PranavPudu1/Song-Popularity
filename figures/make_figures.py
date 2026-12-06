"""Charts for the final presentation, drawn the way the project notebook draws them.

Same setup as notebook/Song_Popularity_Predictor_Final.ipynb: matplotlib + seaborn with
sns.set_theme(style="whitegrid", context="notebook"), and the notebook's own plotting
calls for the stream histograms, the model comparison and predicted-vs-actual.

The numbers come from the final pipeline's saved results in app/artifacts
(report.json and songs.json), so the charts match the slides and the demo.

Run:  python make_figures.py        (needs numpy, pandas, matplotlib, seaborn)
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

HERE = pathlib.Path(__file__).resolve().parent
ARTIFACTS = HERE.parent / "app" / "artifacts"
DPI = 220

report = json.loads((ARTIFACTS / "report.json").read_text())
songs = json.loads((ARTIFACTS / "songs.json").read_text())

sns.set_theme(style="whitegrid", context="notebook")

BLUE, GREEN = "#4C72B0", "#55A868"  # seaborn "deep" blue and green, as in the notebook
SET_LABELS = {"A": "The song alone", "B": "Plus platform reach"}
PALETTE = {SET_LABELS["A"]: BLUE, SET_LABELS["B"]: GREEN}
MODEL_ORDER = report["models"]["order"]


def save(fig, name):
    path = HERE / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("saved", path.name)


# 1. Stream distribution, raw and log1p (figure for slide 5 in the notebook) ---------
dev = pd.DataFrame([{"streams": s["streams"]} for s in songs if s["split"] != "test"])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(dev["streams"] / 1e6, bins=40, color=BLUE)
axes[0].set(title="Raw streams (right-skewed)", xlabel="Streams (millions)", ylabel="Number of songs")
axes[1].hist(np.log1p(dev["streams"]), bins=40, color=GREEN)
axes[1].set(title="log1p(streams)", xlabel="log1p(streams)", ylabel="Number of songs")
plt.tight_layout()
save(fig, "01_stream_distribution.png")

# 2. Model comparison, R² per outer fold (figure for slide 8 in the notebook) ----------
fold_results = pd.DataFrame(
    [
        {"model": model, "feature_set": SET_LABELS[fs], "fold": i, "r2_log": r2}
        for fs in ("A", "B")
        for model in MODEL_ORDER
        for i, r2 in enumerate(report["cv"][fs][model]["r2_log"]["folds"])
    ]
)

fig, ax = plt.subplots(figsize=(7.008, 5.210))
sns.barplot(data=fold_results, x="model", y="r2_log", hue="feature_set", order=MODEL_ORDER,
            palette=PALETTE, errorbar="sd", capsize=0.1, ax=ax)
sns.stripplot(data=fold_results, x="model", y="r2_log", hue="feature_set", order=MODEL_ORDER,
              palette={k: "black" for k in PALETTE}, dodge=True, size=3, legend=False, ax=ax)
ax.set(xlabel="", ylabel="R² on log1p(streams) (higher is better)",
       title="R² by model: mean ± SD over 5 outer folds")
ax.tick_params(axis="x", rotation=15)
ax.legend(title="Feature set", fontsize=9, loc="upper left")
ax.axhline(0, color="grey", lw=1)
plt.tight_layout()
save(fig, "03_model_comparison_r2.png")

# 3. Feature ablation by group, model with all 20 features -------------------------------
abl = pd.DataFrame(report["ranking"]["B"]["ablation_family"]).sort_values("rmse_increase", ascending=False)

fig, ax = plt.subplots(figsize=(6.0, 5.909))
sns.barplot(data=abl, y="family", x="rmse_increase", color=BLUE, ax=ax)
ax.bar_label(ax.containers[0], fmt="%+.3f", padding=3, fontsize=10)
ax.axvline(0, color="black", lw=1)
ax.set(xlabel="Increase in RMSE (log) when the group is removed", ylabel="",
       title="Feature ablation: gradient boosting, all 20 features")
lo, hi = abl["rmse_increase"].min(), abl["rmse_increase"].max()
ax.set_xlim(lo - 0.022, hi + 0.022)
plt.tight_layout()
save(fig, "07_feature_ablation.png")

# 4. Predicted vs actual, model with reach (figure for slide 11 in the notebook) --
d = pd.DataFrame(
    [{"track": s["track"], "streams_true": s["streams"], "streams_pred": s["pred"]["B"]["streams"]} for s in songs]
)

fig, ax = plt.subplots(figsize=(5.983, 5.546))
ax.scatter(d["streams_true"], d["streams_pred"], s=12, alpha=0.5, color=GREEN)
lims = [d[["streams_true", "streams_pred"]].min().min() * 0.8, d[["streams_true", "streams_pred"]].max().max() * 1.2]
ax.plot(lims, lims, "k--", lw=1, label="perfect prediction")
ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims, xlabel="Actual streams", ylabel="Predicted streams",
       title="Plus platform reach\nGradient boosting, all 947 songs")
top = d.loc[d["streams_true"].idxmax()]
ax.annotate(top["track"], xy=(top["streams_true"], top["streams_pred"]),
            xytext=(top["streams_true"] / 30, top["streams_pred"] * 1.15), fontsize=10,
            arrowprops=dict(arrowstyle="->", color="black", lw=1))
ax.legend(loc="upper left")
plt.tight_layout()
save(fig, "04_predicted_vs_actual.png")
