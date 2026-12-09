"""Local dashboard: python dashboard.py  ->  http://127.0.0.1:8791
Reads bot_state.json / events.jsonl / backtest_result.json. Only write action: HALT (kill switch)."""
import json
import os
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import Config

HERE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
RES = getattr(sys, "_MEIPASS", HERE)   # bundled resources (dashboard.html)
CONTROL = None                          # set by app.py: object with .status() .start(mode, all) .stop()


def rj(name, default):
    try:
        with open(os.path.join(HERE, name)) as f:
            return json.load(f)
    except Exception:
        return default


def events(limit=3000):
    out = []
    try:
        with open(os.path.join(HERE, "events.jsonl")) as f:
            for line in f.readlines()[-limit:]:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


def payload():
    return {"state": rj("bot_state.json", None), "backtest": rj("backtest_result.json", None),
            "config": asdict(Config()), "events": events(),
            "bot": CONTROL.status() if CONTROL else None,
            "has_keys": os.path.exists(os.path.join(HERE, "keys.json"))}


CLOUD_URL = "https://raw.githubusercontent.com/yukomagod/neurotrader/demo-reports/report.json"


def cloud():
    """Report of the cloud demo bot (published hourly by the demo-bot workflow). Read-only, no keys."""
    import time
    import urllib.request
    try:
        with urllib.request.urlopen(f"{CLOUD_URL}?_={int(time.time())}", timeout=10) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)[:200]}


def set_halt(v):
    p = os.path.join(HERE, "bot_state.json")
    s = rj("bot_state.json", None)
    if s is not None:
        s["halted"] = v
        json.dump(s, open(p, "w"))


class H(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/api/data"):
            self._send(json.dumps(payload()))
        elif self.path.startswith("/api/cloud"):
            self._send(json.dumps(cloud()))
        elif self.path in ("/", "/index.html"):
            with open(os.path.join(RES, "dashboard.html"), "rb") as f:
                self._send(f.read(), "text/html")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/halt":
            set_halt(True)
            self._send('{"ok":true}')
        elif self.path == "/api/keys":
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if body.get("apiKey") and body.get("secret"):
                with open(os.path.join(HERE, "keys.json"), "w") as f:
                    json.dump({"apiKey": body["apiKey"].strip(), "secret": body["secret"].strip()}, f)
            self._send('{"ok":true}')
        elif self.path.startswith("/api/bot/") and CONTROL:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path.endswith("/start"):
                mode = body.get("mode", "paper")
                if mode == "live":
                    if body.get("confirm") != "LIVE":
                        self._send('{"ok":false,"error":"type LIVE to confirm"}')
                        return
                    open(os.path.join(HERE, "live_confirmed.flag"), "w").close()
                set_halt(False)
                CONTROL.start(mode, bool(body.get("all", mode != "live")))
            else:
                CONTROL.stop()
            self._send('{"ok":true}')
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("Dashboard: http://127.0.0.1:8791")
    ThreadingHTTPServer(("127.0.0.1", 8791), H).serve_forever()
