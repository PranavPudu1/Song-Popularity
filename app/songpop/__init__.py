"""Song Popularity Predictor: data, modelling and serving code behind the demo app."""
import os

# The dataset is under 1,000 rows. Gradient boosting's multi-threading costs far more than
# it saves at this size (40 s per fit instead of under 1 s on a 10-core laptop), so keep
# its thread pool at one. Must be set before numpy and scikit-learn are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
