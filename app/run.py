"""Start the Song Popularity Predictor.

    python run.py            # http://127.0.0.1:8000, opens your browser
    python run.py --rebuild  # rerun the whole analysis first (about 6 minutes)

Needs the packages in requirements.txt. Nothing else: the interface is already built.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
ARTIFACTS = [APP / "artifacts" / n for n in ("report.json", "songs.json", "models.joblib")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Song Popularity Predictor")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--rebuild", action="store_true", help="rerun the analysis before starting")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    os.chdir(APP)
    sys.path.insert(0, str(APP))
    try:
        import uvicorn
    except ImportError:
        sys.exit("Missing packages. Run:  python -m pip install -r requirements.txt")

    if args.rebuild or not all(p.exists() for p in ARTIFACTS):
        print("Building the analysis (cross-validation, test evaluation). This takes about 6 minutes, once.")
        from songpop.build import main as build
        build()

    if not (APP / "web" / "dist" / "index.html").exists():
        sys.exit("The interface has not been built. Run:  cd web && npm install && npm run build")

    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"\n  Song Popularity Predictor is running at {url}\n  Press Ctrl+C to stop.\n")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("songpop.serve:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
