"""RollCall.ai dashboard: a local web app over the session folders that sg6_run.py writes. Standard library only.

    python industry/dashboard/server.py                       # laptop: http://127.0.0.1:8765, opens the browser
    python industry/dashboard/server.py --host 0.0.0.0        # Jetson: teacher's phone on the same network

Sessions: every folder under --root that has attendance.json (session.json, timeline.json, evidence/ optional).
A session folder is a complete record (enrollment photos included), so it can be copied off the Jetson as is.
Binds to 127.0.0.1 by default: the pages show student faces, so the network is opt-in.
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

FROZEN = getattr(sys, "frozen", False)
HERE = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parent          # where index.html lives
BASE = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parents[2] / "runs"
LATE_MIN = 10            # first seen this long after the start -> "late?" flag (the camera may simply not have seen them)


def repo_root(root):
    for p in (root, *root.parents):
        if (p / "module_sg3").is_dir():
            return p
    return None


class Store:
    def __init__(self, root):
        root = Path(root).resolve()
        self.root, self.repo = root, repo_root(root)

    def sessions(self):
        out = []
        for att_path in sorted(self.root.rglob("attendance.json")):
            d = att_path.parent
            try:
                out.append(self.brief(d))
            except Exception as e:                                   # one broken folder must not hide the rest
                print(f"[dashboard] skipping {d}: {e}", flush=True)
        return sorted(out, key=lambda s: (s["date"], s["clock"]), reverse=True)

    def _load(self, d):
        att = json.loads((d / "attendance.json").read_text())
        meta = json.loads((d / "session.json").read_text()) if (d / "session.json").exists() else {}
        tl = json.loads((d / "timeline.json").read_text()) if (d / "timeline.json").exists() else {}
        mt = time.localtime((d / "attendance.json").stat().st_mtime)
        meta.setdefault("title", d.name.replace("_", " "))
        meta.setdefault("room", "")
        meta.setdefault("date", time.strftime("%Y-%m-%d", mt))
        meta.setdefault("clock", "")
        live = bool(tl.get("live")) and time.time() - (d / "attendance.json").stat().st_mtime < 120
        return att, meta, tl, live

    def brief(self, d):
        att, meta, tl, live = self._load(d)
        rows = [s for s in att["students"] if s.get("status") in ("Present", "Uncertain", "Absent")]
        counts = {k: sum(s["status"] == k for s in rows) for k in ("Present", "Uncertain", "Absent")}
        dur = ((tl.get("end") or 0) - (tl.get("start") or 0)) / 60 if tl else None
        return {"id": str(d.relative_to(self.root)).replace("\\", "/"), **meta, "live": live, "counts": counts,
                "enrolled": len(rows), "minutes": round(dur, 1) if dur is not None else None}

    def session(self, sid_path):
        d = (self.root / sid_path).resolve()
        if self.root.resolve() not in d.parents:
            raise FileNotFoundError(sid_path)
        att, meta, tl, live = self._load(d)
        start, end, bin_s = tl.get("start") or 0.0, tl.get("end") or 0.0, tl.get("bin_s", 10)
        seen, ev = tl.get("seen", {}), tl.get("evidence", {})
        rel = lambda v: None if v is None else round(v - start, 1)
        students = []
        for s in att["students"]:
            if s.get("status") not in ("Present", "Uncertain", "Absent"):
                continue
            sid, bins = s["student_id"], seen.get(s["student_id"], [])
            first = rel(s.get("first_seen"))
            students.append({"sid": sid, "name": s["name"].replace("_", " "), "status": s["status"], "first": first,
                             "last": rel(s.get("last_seen")), "decided": rel(s.get("decision_time")), "bins": bins,
                             "seen_s": len(bins) * bin_s, "evidence": ev.get(sid, {}).get("file"),
                             "score": ev.get(sid, {}).get("score"),
                             "enrolled_img": f"enroll_{sid}.jpg" if (d / "evidence" / f"enroll_{sid}.jpg").exists() else None,
                             "late": first is not None and first > LATE_MIN * 60})
        staff = [{"name": v.get("name") or self.staff_names().get(k, k), "evidence": v["file"], "seen_s": len(seen.get(k, [])) * bin_s}
                 for k, v in ev.items() if k.startswith("staff:")]
        n_bins = int((end - start) // bin_s) + 1 if tl else 0
        in_view = [0] * n_bins
        for s in students:
            for b in s["bins"]:
                if b < n_bins:
                    in_view[b] += 1
        return {**self.brief(d), "bin_s": bin_s, "n_bins": n_bins, "seconds": round(end - start, 1),
                "students": students, "staff": staff, "in_view": in_view}

    def student(self, sid):
        hist = []
        for s in self.sessions():
            d = self.session(s["id"])
            for st in d["students"]:
                if st["sid"] == sid:
                    hist.append({"id": s["id"], "date": s["date"], "clock": s["clock"], "title": s["title"], "room": s["room"],
                                 "status": st["status"], "seen_s": st["seen_s"], "seconds": d["seconds"]})
        return hist

    @lru_cache(maxsize=1)
    def staff_names(self):
        p = self.repo / "module_sg3/gallery_staff/student_lookup.private.json" if self.repo else None
        if not p or not p.exists():
            return {}
        return {"staff:" + k: v.get("source_label", k) for k, v in json.loads(p.read_text()).items()}


def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype="application/json", code=200, cache=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            try:
                if path in ("/", "/index.html"):
                    return self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                if path == "/api/sessions":
                    return self.send(store.sessions())
                if path.startswith("/api/session/"):
                    return self.send(store.session(path[len("/api/session/"):]))
                if path.startswith("/api/student/"):
                    return self.send(store.student(path[len("/api/student/"):]))
                if path.startswith("/img/ev/"):                     # /img/ev/<session id>/<file>
                    sid, _, fname = path[len("/img/ev/"):].rpartition("/")
                    f = (store.root / sid / "evidence" / fname).resolve()
                    if store.root.resolve() in f.parents and f.is_file():
                        return self.send(f.read_bytes(), "image/jpeg", cache=True)
                self.send({"error": "not found"}, code=404)
            except FileNotFoundError:
                self.send({"error": "not found"}, code=404)
            except Exception as e:
                self.send({"error": str(e)}, code=500)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(BASE / "sessions"), help="folder holding the session folders")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"no sessions folder at {root}")
    store = Store(root)
    for port in range(a.port, a.port + 20):                         # next free port if 8765 is taken
        try:
            srv = ThreadingHTTPServer((a.host, port), make_handler(store))
            break
        except OSError:
            continue
    url = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{port}/"
    print(f"RollCall.ai dashboard: {url}  (sessions: {root})  Ctrl+C to stop", flush=True)
    if not a.no_browser:
        threading.Timer(0.6, webbrowser.open, (url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
