#!/usr/bin/env python3
"""Run the game's page in a browser of its own and print what the game says.

    cmake --build --preset release --target app_browser
    python3 tools/browser.py -- --neural-radiance --team-soak

What follows -- are the player's options (docs/play.md). The page is served to this
computer only, and Chrome opens it without a window and with an empty profile, so no
window of the user's is touched and none covers it. It ends with the game's own exit
status, or 1 after --limit seconds. --picture keeps the last frame. --serve only
serves the page, to open it by hand in any browser.

NEU_BROWSER names another browser that is built on Chromium. Standard library only.
"""

import argparse
import base64
import contextlib
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome",
    "chromium",
)


class Handler(http.server.SimpleHTTPRequestHandler):
    """The page's files, always the newest ones."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *_):
        pass


class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # A browser that is closed leaves its downloads.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def serve(site, port=0):
    """Serve the folder on this computer. The server, which has yet to run."""
    if not (site / "neu.wasm").is_file():
        sys.exit(f"{site} has no neu.wasm. Build the target app_browser with -DNEU_BUILD_BROWSER=ON.")
    return Server(("127.0.0.1", port), functools.partial(Handler, directory=str(site)))


def find_browser():
    for name in (os.environ.get("NEU_BROWSER"), *BROWSERS):
        path = name and shutil.which(name)
        if path:
            return path
    sys.exit("No Chrome, Edge or Chromium here. NEU_BROWSER can name one.")


class Browser:
    """One page in a browser that nobody sees, spoken to over a pipe."""

    def __init__(self, url, show=print, size=(1920, 1080)):
        executable = find_browser()
        self.show = show
        self.profile = tempfile.TemporaryDirectory(prefix="neu-browser-", ignore_cleanup_errors=True)
        self.answers = {}
        self.last = 0
        self.changed = threading.Condition()
        self.resources = contextlib.ExitStack()
        self.resources.callback(self.profile.cleanup)
        try:
            self.start(executable, url, size)
        except BaseException:
            self.close()
            raise

    def start(self, executable, url, size):
        with contextlib.ExitStack() as child:
            read, self.commands = os.pipe()
            child.callback(os.close, read)
            self.resources.callback(os.close, self.commands)
            self.events, write = os.pipe()
            child.callback(os.close, write)
            self.resources.callback(os.close, self.events)
            # The browser reads commands from file 3 and writes to file 4.
            self.process = subprocess.Popen(
                ["/bin/sh", "-c", f'exec "$@" 3<&{read} 4>&{write}', "sh", executable, "--headless=new",
                 "--remote-debugging-pipe", f"--user-data-dir={self.profile.name}", "--no-first-run",
                 "--no-default-browser-check", f"--window-size={size[0]},{size[1]}", "about:blank"],
                pass_fds=(read, write), stderr=subprocess.DEVNULL)
        self.resources.callback(self.stop)
        self.reader = threading.Thread(target=self.listen, daemon=True)
        self.reader.start()
        self.session = None
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        self.call("Emulation.setDeviceMetricsOverride", width=size[0], height=size[1], deviceScaleFactor=1,
                  mobile=False)
        self.call("Runtime.enable")
        self.call("Page.enable")
        self.call("Page.navigate", url=url)

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.reader.ident is not None:
            self.reader.join(timeout=2)

    def listen(self):
        """Read what the browser says: messages of JSON that end in a zero."""
        rest = b""
        while data := os.read(self.events, 1 << 20):
            *messages, rest = (rest + data).split(b"\0")
            for message in map(json.loads, messages):
                if "id" in message:
                    with self.changed:
                        self.answers[message["id"]] = message
                        self.changed.notify_all()
                elif message["method"] == "Runtime.consoleAPICalled":
                    self.show(" ".join(str(a.get("value", a.get("description", ""))) for a in message["params"]["args"]))
                elif message["method"] == "Runtime.exceptionThrown":
                    details = message["params"]["exceptionDetails"]
                    self.show("Error: " + details.get("exception", {}).get("description", details["text"]))
        with self.changed:
            self.answers = None
            self.changed.notify_all()

    def call(self, method, **params):
        """Ask the browser for something and wait for its answer."""
        self.last += 1
        number = self.last
        message = {"id": number, "method": method, "params": params}
        if self.session:
            message["sessionId"] = self.session
        os.write(self.commands, json.dumps(message).encode() + b"\0")
        with self.changed:
            if not self.changed.wait_for(lambda: self.answers is None or number in self.answers, timeout=30):
                raise TimeoutError(f"The browser does not answer {method}")
            if self.answers is None:
                raise ConnectionError("The browser has ended")
            answer = self.answers.pop(number)
        if "error" in answer:
            raise RuntimeError(f"{method}: {answer['error']['message']}")
        return answer["result"]

    def value(self, script):
        """What the script gives, as the page runs it."""
        answer = self.call("Runtime.evaluate", expression=script, awaitPromise=True, returnByValue=True, userGesture=True)
        return answer["result"].get("value")

    def picture(self, path):
        data = self.call("Page.captureScreenshot", format="png")["data"]
        Path(path).write_bytes(base64.b64decode(data))

    def close(self):
        self.resources.close()


def last_frame(browser, path):
    """Keep the last frame. A game that has ended leaves it under the page's message, which says so. One
    that never drew has only the message."""
    browser.value("if (started) splash.hidden = true")
    browser.picture(path)


def run(site, options, limit, picture, gpu=None, fps=None):
    with contextlib.ExitStack() as stack:
        server = stack.enter_context(serve(site))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)
        parts = [urllib.parse.quote(arg) for arg in options]
        if fps:
            parts.insert(0, f"fps={fps}")
        if gpu:
            parts.insert(0, f"gpu={gpu}")
        query = "&".join(parts)
        browser = Browser(f"http://127.0.0.1:{server.server_port}/?{query}")
        stack.callback(browser.close)
        if picture:
            stack.callback(last_frame, browser, picture)
        end = time.monotonic() + limit
        while time.monotonic() < end:
            time.sleep(0.25)
            status = browser.value("document.body?.dataset.status")
            if status is not None:
                return int(status)
        print(f"It still runs after {limit} s")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", type=Path, default=ROOT / "build" / "release" / "site", help="what app_browser built")
    parser.add_argument("--gpu", choices=("auto", "webgpu", "webgl2"), help="select a renderer for this run")
    parser.add_argument("--fps", type=int, choices=(30, 60), help="browser frame rate target")
    parser.add_argument("--limit", type=float, default=120, help="seconds to wait for the game to end")
    parser.add_argument("--picture", type=Path, help="a PNG file for the last frame")
    parser.add_argument("--serve", type=int, metavar="PORT", help="only serve the page")
    parser.add_argument("options", nargs="*", help="the player's options, after --")
    args = parser.parse_args()
    if args.serve is None:
        sys.exit(run(args.site, args.options, args.limit, args.picture, args.gpu, args.fps))
    print(f"http://localhost:{args.serve}/")
    try:
        with serve(args.site, args.serve) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
