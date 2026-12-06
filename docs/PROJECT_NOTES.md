# Project notes

This file explains how we thought about the project: what question we were answering, every main decision and the reason for it, and how the code runs from the csv to the demo. The [README](../README.md) is the short version. This is the full context.

## 1. The question and how it changed

**What we proposed.** Predict a song's popularity from its features, with a demo where you enter a song's features and get a predicted stream count. The full proposal is in [Project_Proposal.pdf](Project_Proposal.pdf).

**What changed after feedback on the proposal.** Every song in the dataset was already a hit when it was collected, so the data can't forecast a new release. We narrowed the project to one point in time: a snapshot of about 950 popular songs. We also noticed that playlist and chart counts may just reflect popularity a song already has. So instead of one model we compare two feature sets, one without those counts and one with them. This is described in [Progress_Report.pdf](Progress_Report.pdf).

**The final question.** How well can a model predict a hit song's total streams, and what is it actually using to do it: the song itself, or how popular the song already is?

**The answer.** Mostly how popular it already is. See section 4.

## 2. Decisions and why

### Framing

| Decision | Why |
|---|---|
| Regression, not classification | The target is a number, and we wanted to see which features matter. Classification (for example "over a billion streams or not") is in future work. |
| Predict `log1p(streams)`, not raw streams | Streams run from 1.4 million to 3.7 billion and a few giant hits stretch the scale. On the log scale a miss means "how many times off", so a small song and a giant song are treated the same way. |
| Two feature sets: "The song alone" (13 features) and "Plus platform reach" (20 features) | Comparing them shows how much of a prediction comes from the song and how much from already being popular. The 13 are things you would know on release day. |
| Release year and month, not song age | The proposal planned a song age feature, but the dataset has no collection date, so age can't be computed. Release year stands in for it. |

### Data cleaning

| Decision | Why |
|---|---|
| Remove 2 rows with invalid stream counts | One was not a number. One was 2,762 streams in a list where every other song has over a million. We never fill in the target, because that would be inventing the answer. |
| Remove 4 repeated songs, keeping the copy with more streams | Otherwise the same song could sit in both training and validation. |
| Convert 86 numbers stored as text | Deezer playlists and Shazam charts had thousands separators. |
| Missing Shazam counts (50 songs): fill with the training median and add a flag column | The counts are very skewed (median 2, mean 55), so the mean is not a typical value. The flag lets a model tell a real 2 from a filled in 2. |
| Missing key (94 songs): its own "Unknown" category | There is no middle value for a category. No song in the file is labelled C, so the missing ones may be the C songs, but we did not check that. |
| Keep all rows with missing features | Dropping them would lose about 140 of 947 songs. |

### Features

| Decision | Why |
|---|---|
| One-hot encode key and mode | A model can't do math on a letter, and numbering the keys would pretend they have an order. |
| Log and scale the 7 reach counts, scale the other numbers | Reach counts are skewed like streams. Scaling matters for linear regression and Ridge, because Ridge penalises large weights. |
| All preprocessing is fitted on training folds only | So nothing about the validation or test songs leaks into training. In the app this is a scikit-learn pipeline. |

### Splitting and validation

| Decision | Why |
|---|---|
| Split by artist group, not by song | An artist's songs look alike (same album, same release date). If they were on both sides, a model could score well by recognising the artist. |
| A song's group is its most prolific credited artist | We first tried linking every pair of artists who share a song, but collaborations chain together and one group ended up with 47% of the songs. So each song joins the group of its most prolific credited artist. That gives 397 groups. |
| About 20% of groups held out as the test set (181 songs), 766 for development | The test set is opened once, at the end, after the model is chosen. |
| 5 fold cross-validation grouped by artist, with an inner 3 fold search for settings | The inner search picks each model's settings without seeing the fold it is scored on, so the scores are not flattering. |

What the split does not fix: no artist group is on both sides, but 49 of the 181 test songs credit a featured artist who also appears in training. Scores are slightly kinder than a perfectly clean split would give.

### Models

Each model answers a question left open by the one before it.

| Model | The question it answers | Result (R², song alone / with reach) |
|---|---|---|
| Mean baseline | What do you get with no learning at all? | -0.02 / -0.02 |
| Linear regression | What does the simplest model get? | 0.01 / 0.67 |
| Ridge | Was linear regression overfitting? | 0.04 / 0.67. Same score, so no. |
| Random forest (bagging) | Was a straight line too simple? | 0.47 / 0.77 |
| Gradient boosting (boosting) | Same question, the other kind of ensemble | 0.49 / 0.79 |

Settings searched: Ridge alpha from 0.01 to 1000. Random forest max depth, min samples per leaf and max features. Gradient boosting learning rate, max depth and min samples per leaf.

**Choosing the model.** We picked gradient boosting for both feature sets because it had the lowest cross-validated RMSE, and we made that choice before opening the test set. On the test set the random forest was a hair ahead with reach (RMSE 0.456 against 0.473), so the two are close to tied. We kept gradient boosting because changing the choice after seeing the test set would defeat the point of a test set.

### Evaluation

| Decision | Why |
|---|---|
| Main metric: RMSE on log streams | It matches the log target. An RMSE of 0.47 means a typical miss of about 1.6 times. |
| Also R², MAE in streams, and "within 2×" | R² is easy to compare across models. "Within 2×" is the proposal's "same ballpark" test turned into a number. |
| Feature ablation by group, not by single feature | Remove a group, train again, compare RMSE. Groups are used because related features stand in for each other. For example, removing one playlist count changes little while the other two are still there. |
| Extra runs with audio only, release only and reach only | To see where the signal comes from: audio alone 0.00, release alone 0.48, reach alone 0.71. |
| Check the errors for the biggest hits | A model can look good on average and still miss the songs people care about most. The biggest hits are predicted too low: about 1.2 times with reach and 2.5 times without for the top 10%. |

### The demo

| Decision | Why |
|---|---|
| Two estimates side by side, with the real count | It makes the main finding visible on one song. |
| Three buttons that change one group of features | A live version of the ablation: new sound barely moves either estimate, an older release year moves the song alone estimate, less reach moves only the reach estimate. |
| A made-up song has the reach model locked | A song that isn't out yet has no playlists. This is the "snapshot, not a forecast" point. |
| Predictions come with an 80% range and can never be negative | Both were promised in the proposal. The range held the real count for 79% of test songs with reach. |
| Every song is predicted by a model that did not train on its artist | Test songs use the final model. Development songs use the cross-validation model that left them out. |
| Results are computed once and saved | The app, the slides and the notebook all show the same numbers. |

## 3. How the code runs

There are two versions of the same analysis.

**The notebook** (`notebook/Song_Popularity_Predictor_Final.ipynb`) runs top to bottom in 13 steps: load, explore, clean, one-hot, group and split, first look, features, models, nested cross-validation, results, test set, ablation, predictions.

**The app** (`app/`) has the same pipeline as Python modules, plus a web server and an interface.

```
app/data/*.csv
   |
   v
songpop/data.py       load_raw -> clean -> add_groups -> split_dev_test
   |                  (947 songs, 397 artist groups, 766 development / 181 test)
   v
songpop/modeling.py   feature sets, preprocessing, the five models, nested_cv
   |
   v
songpop/build.py      runs everything once and writes app/artifacts/
   |                  report.json   every table and chart number
   |                  songs.json    947 songs with features and predictions
   |                  models.joblib the two final models
   v
songpop/serve.py      loads the artifacts and answers requests
   |                  GET  /api/report, /api/songs, /api/health
   |                  POST /api/predict  (features in, both estimates out)
   v
web/                  the interface (React). web/dist is the built version.
```

`run.py` starts the server. If `app/artifacts/` is missing, or you pass `--rebuild`, it runs `songpop/build.py` first.

**What happens on one prediction.** The interface sends the 20 feature values to `/api/predict`. Each of the two models predicts log streams, which is converted back to streams. The server adds the 80% range, where the estimate sits among the 947 songs, and how much each group of features moved it.

**Other files.** `songpop/names.py` restores about 100 song and artist names that lost their accented letters in the Kaggle file. It is for display only. `tests/test_app.py` checks the cleaning counts, the split, the saved predictions and the API. `figures/make_figures.py` redraws the four slide charts from `app/artifacts/`.

## 4. What we found

| | The song alone | Plus platform reach |
|---|---|---|
| Cross-validation R² (gradient boosting) | 0.49 | 0.79 |
| Test R² | 0.54 | 0.81 |
| Test RMSE (log) | 0.734 | 0.473 |
| Test predictions within 2× | 72% | 90% |

1. **Popularity predicts popularity.** Reach is what makes the prediction good.
2. **Sound tells you almost nothing.** Removing all ten audio features does not hurt the model.
3. **The song alone is really release year.** Older songs have had more years to collect streams. The typical 2023 song has 108 million streams and the typical 2020 song has 812 million.
4. **The biggest hits are predicted too low,** even with reach. Blinding Lights has 3.70 billion streams. The model with reach said 2.51 billion and the song alone model said 659 million.

Things that surprised us: linear regression got almost nothing from the song alone, and a more flexible model only helped because it could use release year better.

## 5. Things to know before trusting a number

- **Rerunning can move cross-validation numbers in the second decimal.** Folds are grouped by artist, and ties between artists with the same number of songs are broken in a different order on different machines. The test split is the same everywhere. This is why the progress report, which ran in Colab, shows slightly different numbers (for example gradient boosting with reach 0.785 there and 0.793 here).
- **It is a snapshot.** No song in the data failed, so nothing here says whether a new song will be a hit.
- **Reach is partly a result of streams.** Both were recorded at the same moment. The strong result is a correlation, not evidence that playlists cause streams.
- **The audio features are ten summary scores,** not the music itself. We can say those scores don't separate bigger hits from smaller ones. We can't say sound doesn't matter.
- **Small data.** 947 songs, 61% of them from 2022 or 2023.

## 6. What we would do next

- Follow songs from release day, including ones that never chart, so the model can be tested on real forecasting.
- Use early reach to predict later streams, to see whether playlists cause streams or just follow them.
- Add things known before release: the artist's audience, label and genre.
- Record the collection date so song age can replace release year.
- Try classification and other models.

## 7. Words we use

| Word | What it means here |
|---|---|
| Feature | An input column the model reads. |
| Target | What the model predicts: total streams, on the log scale. |
| Feature set | Which features a model is allowed to read: the song alone (13) or plus platform reach (20). |
| Reach | Playlist and chart counts on Spotify, Apple Music, Deezer and Shazam. |
| Development set | The 766 songs used for training and cross-validation. |
| Test set | The 181 songs held back and scored once at the end. |
| Fold | One of the 5 parts of the development set. Each takes a turn as the validation part. |
| R² | 0 means no better than always guessing the average. 1 means perfect. |
| RMSE (log) | The typical size of a miss on the log scale. 0.69 is a miss of about 2 times. |
| Within 2× | The prediction is between half and double the real count. |
| Ablation | Removing a group of features and training again to see how much worse the model gets. |
