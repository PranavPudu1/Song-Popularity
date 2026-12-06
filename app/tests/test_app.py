"""Checks for the pipeline and the prediction API.

    python -m unittest discover -s tests -v
"""
import json
import math
import sys
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))

from fastapi.testclient import TestClient  # noqa: E402

from songpop import data  # noqa: E402
from songpop.serve import app  # noqa: E402

REPORT = json.loads((APP / "artifacts" / "report.json").read_text())
SONGS = json.loads((APP / "artifacts" / "songs.json").read_text())
client = TestClient(app)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.dev, cls.test, cls.info = data.prepare()

    def test_cleaning_matches_the_notebook(self):
        self.assertEqual([s["rows"] for s in self.info["cleaning"]["steps"]], [953, 951, 951, 947])

    def test_split_sizes(self):
        self.assertEqual((len(self.dev), len(self.test)), (766, 181))

    def test_no_artist_group_on_both_sides(self):
        self.assertFalse(set(self.dev["group"]) & set(self.test["group"]))

    def test_streams_is_never_an_input(self):
        for fs in REPORT["feature_sets"].values():
            self.assertNotIn("streams", fs["columns"])
            self.assertNotIn("track_name", fs["columns"])
            self.assertNotIn("artists", fs["columns"])


class ArtifactTests(unittest.TestCase):
    def test_every_song_has_a_valid_prediction(self):
        self.assertEqual(len(SONGS), 947)
        for s in SONGS:
            for k in ("A", "B"):
                p = s["pred"][k]
                self.assertGreaterEqual(p["lo"], 0)
                self.assertLessEqual(p["lo"], p["streams"])
                self.assertLessEqual(p["streams"], p["hi"])

    def test_each_group_sits_in_exactly_one_partition(self):
        """A development song is predicted by the fold model that left its fold out, so a
        group confined to one fold means that model never trained on that group."""
        where = {}
        for s in SONGS:
            part = "test" if s["split"] == "test" else f"fold{s['fold']}"
            where.setdefault(s["group_key"], set()).add(part)
        self.assertEqual({g: p for g, p in where.items() if len(p) > 1}, {})

    def test_damaged_name_splits_are_disclosed(self):
        """Readable names reveal artists the damaged file split in two; the app must list every one."""
        where = {}
        for s in SONGS:
            part = "test" if s["split"] == "test" else f"fold{s['fold']}"
            where.setdefault(s["group"], set()).add(part)
        found = sorted(g for g, p in where.items() if len(p) > 1)
        disclosed = sorted(d["artist"] for d in REPORT["data"]["groups"]["damaged_name_splits"])
        self.assertEqual(found, disclosed)
        self.assertFalse(any(d["crosses_test"] for d in REPORT["data"]["groups"]["damaged_name_splits"]))

    def test_test_set_was_scored_for_every_model(self):
        for k in ("A", "B"):
            self.assertEqual(set(REPORT["test"]["results"][k]), set(REPORT["models"]["order"]))
            self.assertEqual(REPORT["test"]["results"][k][REPORT["models"]["chosen"][k]]["n"], 181)

    def test_range_is_roughly_calibrated(self):
        for k in ("A", "B"):
            self.assertTrue(0.70 <= REPORT["ranges"][k]["coverage_test"] <= 0.90)

    def test_reach_beats_song_alone_on_the_test_set(self):
        a = REPORT["test"]["results"]["A"][REPORT["models"]["chosen"]["A"]]
        b = REPORT["test"]["results"]["B"][REPORT["models"]["chosen"]["B"]]
        self.assertLess(b["rmse_log"], a["rmse_log"])
        self.assertGreater(b["spearman"], 0.8)


class ApiTests(unittest.TestCase):
    def post(self, features, song_id=None):
        return client.post("/api/predict", json={"features": features, "song_id": song_id})

    def test_health(self):
        r = client.get("/api/health").json()
        self.assertTrue(r["ok"])
        self.assertEqual(r["songs"], 947)

    def test_live_predictions_equal_stored_ones(self):
        for s in SONGS[::12]:
            out = self.post(s["features"], s["id"]).json()
            for k in ("A", "B"):
                self.assertTrue(math.isclose(out[k]["streams"], s["pred"][k]["streams"], rel_tol=1e-9), s["track"])
                self.assertTrue(math.isclose(out[k]["lo"], s["pred"][k]["lo"], rel_tol=1e-9))
                self.assertTrue(math.isclose(out[k]["hi"], s["pred"][k]["hi"], rel_tol=1e-9))

    def test_development_songs_use_a_fold_model(self):
        dev = next(s for s in SONGS if s["split"] == "dev")
        test = next(s for s in SONGS if s["split"] == "test")
        self.assertEqual(self.post(dev["features"], dev["id"]).json()["source"], "fold")
        self.assertEqual(self.post(test["features"], test["id"]).json()["source"], "final")
        self.assertEqual(self.post(dev["features"]).json()["source"], "final")

    def test_custom_song_with_missing_values(self):
        f = {x["name"]: x["typical"] for x in REPORT["features"]}
        f.update({"key": None, "in_shazam_charts": None, "released_year": 2023, "released_month": 6, "artist_count": 1})
        r = self.post(f)
        self.assertEqual(r.status_code, 200)
        out = r.json()
        for k in ("A", "B"):
            self.assertGreater(out[k]["streams"], 0)
            self.assertLessEqual(out[k]["lo"], out[k]["streams"])
            self.assertTrue(0 <= out[k]["percentile"] <= 1)
        self.assertEqual(len(out["nearest"]), 3)

    def test_extreme_inputs_never_go_negative(self):
        f = {x["name"]: (x.get("min", x["typical"]) if x["kind"] == "number" else x["typical"]) for x in REPORT["features"]}
        out = self.post(f).json()
        self.assertGreaterEqual(out["A"]["lo"], 0)
        self.assertGreaterEqual(out["B"]["lo"], 0)

    def test_bad_requests_are_rejected(self):
        f = {x["name"]: x["typical"] for x in REPORT["features"]}
        self.assertEqual(self.post({**f, "energy": 250}).status_code, 422)
        self.assertEqual(self.post({**f, "released_month": 13}).status_code, 422)
        self.assertEqual(self.post(f, song_id=10**6).status_code, 404)

    def test_interface_is_served(self):
        r = client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Song Popularity Predictor", r.text)


if __name__ == "__main__":
    unittest.main()
