"""EXE entry point: dashboard + bot controller in one window-less app. Opens the browser."""
import os
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer

import dashboard

BASE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, "frozen", False) else __file__))
os.chdir(BASE)  # state/log files live next to the exe
PORT = 8791


class Control:
    def __init__(self):
        self.thread, self.stop_ev, self.mode, self.err = None, threading.Event(), None, None

    def status(self):
        return {"running": bool(self.thread and self.thread.is_alive()), "mode": self.mode, "error": self.err}

    def start(self, mode, use_all):
        if self.status()["running"]:
            return
        import bot
        self.stop_ev = threading.Event()
        self.mode, self.err = mode, None

        def target():
            try:
                bot.run_bot(mode, use_all, self.stop_ev)
            except SystemExit as e:
                self.err = str(e)
            except Exception as e:
                self.err = repr(e)

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_ev.set()


if __name__ == "__main__":
    dashboard.CONTROL = Control()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), dashboard.H)
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    print(f"NeuroTrader: http://127.0.0.1:{PORT}  (Ctrl+C to quit)")
    srv.serve_forever()
