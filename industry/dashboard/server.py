"""RollCall.ai dashboard: a local web app over the session folders that sg6_run.py writes. Standard library only.

    python industry/dashboard/server.py                       # laptop: http://127.0.0.1:8765, opens the browser
    python industry/dashboard/server.py --host 0.0.0.0        # Jetson: teacher's phone on the same network

Sessions: every folder under --root that has attendance.json (session.json, timeline.json, evidence/ optional).
A session folder is a complete record (enrollment photos included), so it can be copied off the Jetson as is.
Binds to 127.0.0.1 by default: the pages show student faces, so the network is opt-in.
"""
import argparse
import csv
import atexit
import io
import json
import subprocess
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
DEMO = {"start": 2100, "duration": 180, "date": "2026-10-06", "clock": "12:30", "room": "CR #29 (recording, replayed live)",
        "video": "Class Dataset/CR # 29 - Tuesday 6 Oct 2026 - 1155 to 1305.mp4", "staff": "Tauseef"}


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
            if d.parent.name == "demo":                               # demo replays stay out of the course register
                continue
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
        review = json.loads((d / "review.json").read_text()) if (d / "review.json").exists() else {}
        for row in att["students"]:                                  # the instructor's decision wins; keep the system's
            row["auto"] = row.get("status")
            if row["student_id"] in review and row.get("status") in ("Present", "Uncertain", "Absent"):
                row["status"] = review[row["student_id"]]["status"]
                row["reviewed"] = review[row["student_id"]]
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
                             "late": first is not None and first > LATE_MIN * 60,
                             "auto": s.get("auto", s["status"]), "reviewed": s.get("reviewed")})
        staff = [{"name": v.get("name") or self.staff_names().get(k, k), "evidence": v["file"], "seen_s": len(seen.get(k, [])) * bin_s}
                 for k, v in ev.items() if k.startswith("staff:")]
        n_bins = int((end - start) // bin_s) + 1 if tl else 0
        in_view = [0] * n_bins
        for s in students:
            for b in s["bins"]:
                if b < n_bins:
                    in_view[b] += 1
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        system = {k: summ.get(k) for k in ("frames", "fps_end_to_end", "device", "peak_rss_mb", "detections",
                                           "tracks_confirmed", "stream_drops", "every")}
        system["ms_total"] = (summ.get("ms_per_frame") or {}).get("total")
        system["ms_stages"] = {k: v["mean"] for k, v in (summ.get("ms_per_frame") or {}).items() if v and k != "total"}
        return {**self.brief(d), "bin_s": bin_s, "n_bins": n_bins, "seconds": round(end - start, 1),
                "students": students, "staff": staff, "in_view": in_view, "system": system if summ else None}

    def review(self, sess, sid, status):
        """Instructor confirms or overrides one decision; status None removes the override."""
        d = (self.root / sess).resolve()
        if self.root not in d.parents or not (d / "attendance.json").exists():
            raise FileNotFoundError(sess)
        if status not in (None, "Present", "Absent"):
            raise ValueError("status must be Present, Absent or null")
        f = d / "review.json"
        rv = json.loads(f.read_text()) if f.exists() else {}
        if status is None:
            rv.pop(sid, None)
        else:
            rv[sid] = {"status": status, "by": "instructor", "at": time.strftime("%Y-%m-%d %H:%M")}
        f.write_text(json.dumps(rv, indent=1))
        return rv.get(sid)

    def export_csv(self, sess):
        d = self.session(sess)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Course", d["title"], "Room", d["room"], "Date", d["date"], "Start", d["clock"]])
        w.writerow(["Name", "Student ID", "Status", "System decision", "Reviewed", "Minutes seen", "First seen (s)", "Last seen (s)"])
        for st in sorted(d["students"], key=lambda r: r["name"]):
            w.writerow([st["name"], st["sid"], st["status"], st["auto"], "yes" if st["reviewed"] else "",
                        round(st["seen_s"] / 60, 1), st["first"], st["last"]])
        return buf.getvalue()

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


class Demo:
    """'Play 3-minute demo': runs sg6_run.py on a stretch of the CR #29 recording at real speed (like the live camera)
    into <root>/demo/<time>/, with the annotated frame written to live.jpg for the browser. One demo at a time."""

    def __init__(self, store, video):
        self.store, self.video, self.proc, self.dir, self.t0 = store, video, None, None, None
        atexit.register(self.kill)

    def gallery(self):
        repo = self.store.repo
        for g in ("gallery_class_v3", "gallery_class"):                # the newest class enrollment, if present
            if (repo / "module_sg3" / g / "sface_gallery.npz").exists():
                return repo / "module_sg3" / g
        raise FileNotFoundError("no class gallery in module_sg3")

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, title):
        if self.running():
            return self.status()
        repo = self.store.repo
        if repo is None or not Path(self.video).is_file():
            raise FileNotFoundError(f"demo video not found: {self.video}")
        self.dir = self.store.root / "demo" / time.strftime("%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        py = "python" if FROZEN else sys.executable                    # the EXE uses the laptop's Python environment
        cmd = [py, str(repo / "industry" / "sg6_run.py"), "--source", str(self.video), "--realtime",
               "--start", str(DEMO["start"]), "--duration", str(DEMO["duration"]), "--gallery", str(self.gallery()),
               "--staff-names", DEMO["staff"], "--preview", str(self.dir / "live.jpg"), "--save-every", "3", "--demo",
               "--title", title or "Class", "--room", DEMO["room"], "--date", DEMO["date"], "--clock", DEMO["clock"],
               "--out", str(self.dir)]
        log = open(self.dir / "run.log", "w")
        self.proc = subprocess.Popen(cmd, cwd=str(repo), stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.t0 = time.time()
        return self.status()

    def stop(self):
        if self.running():
            (self.dir / "STOP").touch()                                # sg6_run stops cleanly and writes the final files
        return self.status()

    def kill(self):
        if self.running():
            self.proc.kill()

    def latest(self):
        root = self.store.root / "demo"
        runs = sorted(p for p in root.iterdir() if (p / "attendance.json").exists()) if root.is_dir() else []
        return self.dir if self.dir and (self.dir / "attendance.json").exists() else (runs[-1] if runs else None)

    def status(self):
        d, run = self.latest(), self.running()
        out = {"running": run, "duration": DEMO["duration"], "elapsed": round(time.time() - self.t0, 1) if run else None,
               "starting": run and (d is None or d != self.dir), "session": None, "error": None}
        if d is not None and (not run or d == self.dir):
            out["session"] = self.store.session(str(d.relative_to(self.store.root)).replace("\\", "/"))
        if not run and self.proc is not None and self.proc.returncode not in (0, None) and self.dir:
            out["error"] = (self.dir / "run.log").read_text(errors="replace")[-600:]
        return out


def make_handler(store, demo):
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

        def mjpeg(self):
            """multipart JPEG stream of the demo's live.jpg: plays in a plain <img> tag."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last, idle = 0.0, 0
            try:
                while idle < 600:                                         # 60 s with no new frame: stop
                    f = demo.dir / "live.jpg" if demo.dir else None
                    m = f.stat().st_mtime if f and f.exists() else 0.0
                    if m != last:
                        jpg, last, idle = f.read_bytes(), m, 0
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                         str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                    else:
                        idle += 1
                        if not demo.running() and idle > 20:
                            break
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            try:
                if path in ("/", "/index.html"):
                    return self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                if path == "/api/sessions":
                    return self.send(store.sessions())
                if path == "/api/demo":
                    return self.send(demo.status())
                if path == "/demo/stream.mjpg":
                    return self.mjpeg()
                if path == "/demo/last.jpg":
                    d = demo.latest()
                    if d and (d / "live.jpg").is_file():
                        return self.send((d / "live.jpg").read_bytes(), "image/jpeg")
                if path.startswith("/api/session/"):
                    return self.send(store.session(path[len("/api/session/"):]))
                if path.startswith("/api/student/"):
                    return self.send(store.student(path[len("/api/student/"):]))
                if path.startswith("/api/export/") and path.endswith(".csv"):
                    sess = path[len("/api/export/"):-4]
                    body = store.export_csv(sess).encode("utf-8-sig")              # BOM so Excel reads names right
                    self.send_response(200)
                    self.send_header("Content-Type", "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="attendance_{sess.replace("/", "_")}.csv"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    return self.wfile.write(body)
                if path.startswith("/assets/"):
                    f = (HERE / "assets" / Path(path).name)
                    if f.is_file():
                        return self.send(f.read_bytes(), "image/png" if f.suffix == ".png" else "image/svg+xml", cache=True)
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

        def do_POST(self):
            if self.path not in ("/api/review", "/api/demo/start", "/api/demo/stop"):
                return self.send({"error": "not found"}, code=404)
            if self.client_address[0] not in ("127.0.0.1", "::1"):              # phones on the LAN can look, not change
                return self.send({"error": "changes only from the dashboard machine"}, code=403)
            try:
                if self.path == "/api/demo/start":
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                    return self.send(demo.start(body.get("title")))
                if self.path == "/api/demo/stop":
                    return self.send(demo.stop())
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
                self.send({"ok": True, "review": store.review(body["session"], body["sid"], body.get("status"))})
            except (KeyError, ValueError, FileNotFoundError) as e:
                self.send({"error": str(e)}, code=400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(BASE / "sessions"), help="folder holding the session folders")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--demo-video", default="", help="recording for the 'Play 3-minute demo' button")
    a = ap.parse_args()
    root = Path(a.root)
    if not root.is_dir():
        sys.exit(f"no sessions folder at {root}")
    store = Store(root)
    video = Path(a.demo_video) if a.demo_video else (store.repo.parents[1] / DEMO["video"] if store.repo else Path(DEMO["video"]))
    demo = Demo(store, video)
    for port in range(a.port, a.port + 20):                         # next free port if 8765 is taken
        try:
            srv = ThreadingHTTPServer((a.host, port), make_handler(store, demo))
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
