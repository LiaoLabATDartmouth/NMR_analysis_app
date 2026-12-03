"""Launch the installed application locally; no data is sent to a remote service."""
from __future__ import annotations

import argparse
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import webbrowser


def _open_when_ready(url):
    for _ in range(100):
        try:
            with urllib.request.urlopen(url + '/_dash-layout', timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(.2)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Liao lab 1H NMR data analysis app')
    parser.add_argument('--root', type=Path, default=Path.cwd(),
                        help='Initial data/workspace folder (default: current directory).')
    parser.add_argument('--port', type=int, default=8050)
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser automatically.')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if not args.root.is_dir():
        parser.error('--root must be an existing folder')
    from .ui import create_app
    try:
        app = create_app(args.root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    url = f'http://127.0.0.1:{args.port}'
    print(f'Open {url}. Keep this Terminal window open; press Control-C to stop.', flush=True)
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    app.run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False)


if __name__ == '__main__':
    main()
