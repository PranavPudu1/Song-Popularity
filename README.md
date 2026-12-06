# Song Popularity Predictor

Final project for I 320D Applied Machine Learning with Python (Fall 2026).

**Team Machine Learners:** Aakanksha Mahajan, Pranav Pudu, Saanvika Katakam, Sai Preetam Earanti

We predict how many Spotify streams a hit song has. Then we check what that prediction really depends on: the song itself, or how popular the song already is.

- **Live demo:** https://song-popularity-predictor-production.up.railway.app
- **Notebook on Google Colab:** https://colab.research.google.com/drive/1vle-OMjntOHaiSA7hqvvhqRxVefdkFO5
- **Slides:** [slides/Song_Popularity_Predictor_Slides.pdf](slides/Song_Popularity_Predictor_Slides.pdf)
- **Project notes:** [docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md) explains every decision we made and why, and how the code runs.

![The demo comparing two estimates for Blinding Lights](images/demo_two_estimates.png)

## The idea

Every song gets two predictions from two versions of the same model.

| Feature set | Features | What it knows |
|---|---|---|
| The song alone | 13 | How the song sounds and when it came out. Things you know on release day. |
| Plus platform reach | 20 | The same 13, plus playlist and chart counts from Spotify, Apple Music, Deezer and Shazam. |

Comparing the two shows how much of the prediction comes from the song and how much comes from already being popular.

## What we found

- **Popularity predicts popularity.** With reach, gradient boosting gets R² 0.81 on 181 test songs it never saw. 90% of its predictions are within 2× of the real count.
- **How a song sounds tells you almost nothing.** The audio features on their own score R² 0.00. Removing all ten from the full model does not hurt it.
- **The song alone is really release year.** It gets R² 0.54 on the test set, and almost all of that comes from the release year. Older songs have had more years to collect streams.
- **The biggest hits are predicted too low.** For the top 10% of songs the predictions are about 1.2× too low with reach and 2.5× too low without.

Cross-validation R² on log streams (5 folds, higher is better):

| Model | The song alone | Plus platform reach |
|---|---|---|
| Mean baseline | -0.02 | -0.02 |
| Linear regression | 0.01 | 0.67 |
| Ridge | 0.04 | 0.67 |
| Random forest | 0.47 | 0.77 |
| Gradient boosting | 0.49 | 0.79 |

Test set (181 songs, scored once at the end, gradient boosting):

| Feature set | RMSE (log) | R² | MAE | Within 2× |
|---|---|---|---|---|
| The song alone | 0.734 | 0.54 | 272M streams | 72% |
| Plus platform reach | 0.473 | 0.81 | 164M streams | 90% |

| | |
|---|---|
| ![Streams before and after the log transform](figures/01_stream_distribution.png) | ![R² by model](figures/03_model_comparison_r2.png) |
| ![Feature ablation by group](figures/07_feature_ablation.png) | ![Predicted against actual streams](figures/04_predicted_vs_actual.png) |

## The data

[Spotify Most Streamed Songs](https://www.kaggle.com/datasets/abdulszz/spotify-most-streamed-songs) from Kaggle (CC0 public domain). It has 953 rows and 25 columns. After cleaning we have 947 songs.

- **Target:** `streams`, the total Spotify stream count. We predict `log1p(streams)` because a few giant hits stretch the scale.
- **Audio features (10):** bpm, key, mode, danceability, valence, energy, acousticness, instrumentalness, liveness, speechiness.
- **Release features (3):** release year, release month, number of artists.
- **Reach features (7):** playlist and chart counts on Spotify, Apple Music and Deezer, and Shazam charts.
- **Not used (4):** track name, artist name (only used to group songs by artist), release day, cover url.

Cleaning and preprocessing:

1. Removed 2 rows with broken stream counts and 4 songs that appeared twice (953 to 951 to 947).
2. Converted 86 numbers that were stored as text.
3. One-hot encoded key and mode. Songs with no key get their own "Unknown" category.
4. Filled missing Shazam counts with the training median and added a flag column for them.
5. Took the log of the reach counts and scaled the numeric features.

Every song in this data was already a hit when it was collected, so this is a snapshot and not a forecast.

## The method

1. **Split by artist.** 766 songs for development and 181 for the test set. All of an artist's songs stay on one side, so a model can't just recognize the artist.
2. **Five models.** Mean baseline, linear regression, Ridge, random forest and gradient boosting, each trained on both feature sets.
3. **Cross-validation.** 5 folds grouped by artist, with an inner 3-fold search to pick each model's settings.
4. **Metrics.** RMSE on log streams is the main one. We also report R², MAE and the share of predictions within 2× of the real count.
5. **Feature ablation.** Remove one group of features, train again and see how much worse the error gets.
6. **Test set.** Opened once at the end, after the model was chosen.

## What is in this repo

| Path | What it is |
|---|---|
| `notebook/Song_Popularity_Predictor_Final.ipynb` | The full analysis from loading the data to the test set, with all outputs saved. |
| `app/` | The demo web app. |
| `app/songpop/` | The same pipeline as Python modules: `data.py` (cleaning and split), `modeling.py` (features and models), `build.py` (runs everything), `serve.py` (the web server). |
| `app/artifacts/` | Saved results and trained models the app loads. |
| `app/data/` | The Kaggle csv. |
| `app/web/` | The interface (React and TypeScript). `web/dist/` is the built version. |
| `app/tests/` | Checks for the pipeline and the API. |
| `figures/` | The four charts from the slides and the script that draws them. |
| `slides/` | The presentation as a PDF. |
| `docs/` | Project notes (the decisions and the reasons behind them), our project proposal and progress report. |

## How to run it

### The notebook

The easiest way is the [Colab link](https://colab.research.google.com/drive/1vle-OMjntOHaiSA7hqvvhqRxVefdkFO5). All outputs are already saved, so you can read it without running anything.

To run it yourself, use **Runtime > Run all** in Colab. It downloads the data from Kaggle by itself and needs no login. A full run takes a few minutes.

To run it on your own computer:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r app/requirements.txt matplotlib seaborn kagglehub notebook
jupyter notebook notebook/Song_Popularity_Predictor_Final.ipynb
```

If you rerun it on a different machine, the cross-validation numbers can move a little in the second decimal. The folds are grouped by artist, and ties between artists with the same number of songs get broken in a different order on different machines. The saved outputs are the numbers in our slides.

### The demo app

You need Python 3.12. You don't need Node, because the interface is already built.

```bash
cd app
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```

Your browser opens at http://localhost:8000. Stop it with Ctrl+C.

In the app:

1. Pick a song (or make one up).
2. See which features each model reads.
3. See how the models learned.
4. Compare the two estimates with the real stream count. Three buttons change one group of features at a time, so you can see which estimate moves.

![Picking a song in the demo](images/demo_pick_a_song.png)

### Rebuild the results

The app loads saved results from `app/artifacts/`. To run the whole analysis again from the csv:

```bash
cd app
python run.py --rebuild
```

This takes about six minutes.

### Run the checks

```bash
cd app
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

### Redraw the figures

```bash
python -m pip install matplotlib seaborn
python figures/make_figures.py
```

### Change the interface

Only needed if you edit the files in `app/web/src`.

```bash
cd app/web
npm install
npm run build
```

## Limitations

- **A snapshot, not a forecast.** No song in the data ever failed, so the model can't say whether a new release will be a hit.
- **Reach is partly a result of streams.** Playlist and chart counts were recorded at the same time as the streams, so the strong result with reach is a correlation and not a cause.
- **No collection date.** We can't compute a song's age, so release year stands in for it.
- **Small data and one framing.** 947 songs, and we only tried regression.

## Future work

- Follow songs from release day, including ones that never chart.
- Use early reach to predict later streams, to see whether playlists cause streams or just follow them.
- Add things known before release, like the artist's audience, label and genre.
- Try classification and other models.

## References

- Dataset: Muhammad Abdullah, [Spotify Most Streamed Songs](https://www.kaggle.com/datasets/abdulszz/spotify-most-streamed-songs), Kaggle, CC0 public domain.
- [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) for the analysis.
- [matplotlib](https://matplotlib.org) and [seaborn](https://seaborn.pydata.org) for the charts.
- [FastAPI](https://fastapi.tiangolo.com) and [Uvicorn](https://www.uvicorn.org) for the web server.
- [React](https://react.dev), [Vite](https://vite.dev) and [D3](https://d3js.org) for the interface.

This is a class project and is not affiliated with Spotify.
