"""Live showcase in the browser: SUMO runs on this computer while you watch.

Needs the outputs of the full run (results/). Run scripts/record_showcase.py once
beforehand so the page can fall back to recordings.

    python scripts/showcase.py
"""
import argparse
import sys
import webbrowser

import traffic  # noqa: F401  (must come before pandas)

from traffic.config import load_settings
from traffic.showcase.data import page_data
from traffic.showcase.page import build_page
from traffic.showcase.record import load_recordings
from traffic.showcase.server import HOST, make_server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="only start the server")
    args = parser.parse_args()

    s = load_settings()
    try:
        recordings = load_recordings(s)
        server = make_server(s, build_page(page_data(s, True, recordings)), args.port)
    except FileNotFoundError as error:
        sys.exit(f"Results are missing ({error.filename}). Run scripts/run_all.py first.")
    except OSError as error:
        sys.exit(f"Could not start on port {args.port}: {error}. Try --port {args.port + 1}.")

    address = f"http://{HOST}:{args.port}/"
    if not recordings:
        print("No recordings yet, so there is no fallback: run scripts/record_showcase.py.")
    print(f"Showcase on {address}  (Ctrl+C stops it)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
