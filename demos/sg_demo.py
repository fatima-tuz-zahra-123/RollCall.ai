"""Live demo of one subgroup's stage on a short piece of the CR #29 lecture, in a window beside VS Code.

Each mode runs that subgroup's own module (module_sg1 ... module_sg5, integration/) and draws what it does:

    python demos/sg_demo.py --sg 1     # SG-1  face detection: every face, its box and confidence
    python demos/sg_demo.py --sg 2     # SG-2  quality gates + alignment: accepted vs rejected (with reason), aligned faces
    python demos/sg_demo.py --sg 3     # SG-3  recognition, one frame at a time: name + score, enrolled vs captured
    python demos/sg_demo.py --sg 4     # SG-4  tracking: track IDs, trails, a name locking after 3 agreeing results
    python demos/sg_demo.py --sg 5     # SG-5  attendance decision: sightings filling up, students turning Present
    python demos/sg_demo.py --sg 6     # SG-6  the whole system: time per stage, FPS, memory

Options: --start 2100 --duration 60 (seconds into the lecture), --ids (coded IDs instead of names),
--loop (replay the clip), --video PATH. Press q (or Esc) in the window to stop.
The window contains classmates' faces: keep recordings of it inside the course.
"""
import argparse
import ctypes
import json
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import psutil

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "integration", REPO / "module_sg2"):
    sys.path.insert(0, str(p))

VIDEO = REPO.parents[1] / "Class Dataset" / "CR # 29 - Tuesday 6 Oct 2026 - 1155 to 1305.mp4"
GALLERY = REPO / "module_sg3" / "gallery_class_v3"
LECTURE_START = (11, 55)                               # CR #29 began at 11:55

# open-set rules: a name needs score >= 0.40 and a 0.10 lead over the runner-up. 0.08 (the industry default) still let
# one non-enrolled face in this clip take an enrolled name; 0.10 did not (replay of this clip, 18 Dec)
ID_THR, MARGIN = 0.40, 0.10

TITLES = {
    1: ("SG-1  Face detection", "YOLOv12n-face finds every face in the 2560x1440 frame (input 1280 px)"),
    2: ("SG-2  Quality gates + alignment", "5 landmarks, size / pose / tilt / light / blur gates, 112x112 aligned face for SG-3"),
    3: ("SG-3  Face recognition", "SFace 128-d embedding vs the enrolled gallery, one frame at a time (no tracking yet)"),
    4: ("SG-4  Tracking + identity", "Kalman + Hungarian keeps a track ID per face; a name locks after 3 agreeing results"),
    5: ("SG-5  Attendance decision", "Present after 20 confident sightings within 60 s (N-of-M rule)"),
    6: ("SG-6  Whole system", "SG-1 > SG-4 > SG-2 > SG-3 > SG-4 > SG-5 in one program: time per stage"),
}

# colours (BGR)
BG, PANEL, INK, SOFT = (36, 27, 14), (58, 40, 22), (251, 248, 246), (222, 199, 185)
BLUE, GREEN, RED, AMBER, GREY = (245, 176, 141), (120, 200, 90), (90, 90, 235), (60, 190, 245), (190, 190, 190)
FONT, FONT_B = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
VW, VH, PW, HEAD = 1280, 720, 420, 84                  # video area, side panel width, header height
TRACK_COLOURS = [(245, 176, 141), (141, 214, 245), (180, 141, 245), (141, 245, 196), (245, 141, 200),
                 (120, 200, 255), (255, 210, 120), (160, 230, 120), (230, 150, 150), (150, 200, 230)]


def text(img, s, xy, scale=0.6, col=INK, thick=1, font=FONT):
    cv2.putText(img, s, xy, font, scale, col, thick, cv2.LINE_AA)


def tag(img, s, x, y, col, scale=0.5):
    """Filled name tag with dark text, sitting on top of a box."""
    (w, h), b = cv2.getTextSize(s, FONT, scale, 1)
    y0 = max(0, y - h - b - 6)
    cv2.rectangle(img, (x, y0), (x + w + 8, y0 + h + b + 6), col, -1)
    cv2.putText(img, s, (x + 4, y0 + h + 3), FONT, scale, (20, 20, 20), 1, cv2.LINE_AA)


def clock(t):
    m = LECTURE_START[1] + int(t // 60)
    return f"{LECTURE_START[0] + m // 60:02d}:{m % 60:02d}:{int(t % 60):02d}"


def screen_size():
    try:
        u = ctypes.windll.user32
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


class Frames:
    """Every Nth frame of the lecture between start and start + duration; timestamp = seconds into the lecture."""

    def __init__(self, path, start, duration, every):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open the video: {path}\n(give --video PATH)")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.start, self.duration, self.every = start, duration, every
        self.rewind()

    def rewind(self):
        self.i = int(round(self.start * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.i)
        self.end = self.i + int(self.duration * self.fps)

    def read(self):
        while self.i < self.end:
            if not self.cap.grab():
                return None
            i, self.i = self.i, self.i + 1
            if i % self.every == 0:
                ok, frame = self.cap.retrieve()
                if ok:
                    return i, i / self.fps, frame
        return None


class Demo:
    def __init__(self, a):
        self.a, self.sg = a, a.sg
        from sg1_adapter import SG1Detector
        self.sg1 = SG1Detector(imgsz=1280)                                       # SG-1 (module_sg1 weights)
        self.ms = defaultdict(lambda: deque(maxlen=30))
        self.n, self.wall0 = 0, time.perf_counter()
        if self.sg >= 2:
            import sg2_quality                                                    # SG-2 (module_sg2)
            self.sg2q = sg2_quality
            self.sg2_cfg = sg2_quality.load_config(str(REPO / "module_sg2" / "config" / "cctv_v3.json"))
            self.reasons = Counter()
            self.aligned = deque(maxlen=12)
        if self.sg >= 3:
            from module_sg3.sg3_core import load_config, make_recognizer        # SG-3 (module_sg3)
            self.rec = make_recognizer("sface", {**load_config(), "gallery_dir": str(GALLERY)})
            self.rec.load()
            self.gal = list(self.rec.gallery.items())
            lookup = json.loads((GALLERY / "student_lookup.private.json").read_text())
            self.names = {k: (k if a.ids else v.get("source_label", k)) for k, v in lookup.items()}
            self.enroll = {}
            for f in (GALLERY / "_enroll_faces").glob("enroll_*.jpg"):
                self.enroll[f.stem[len("enroll_"):]] = cv2.resize(cv2.imread(str(f)), (64, 64))
            self.recent = deque(maxlen=7)
        if self.sg >= 4:
            from module_sg4.tracker import FaceTracker, UNKNOWN                  # SG-4 (module_sg4)
            self.UNKNOWN = UNKNOWN
            self.tracker = FaceTracker({"ID_THR": ID_THR, "FRAME_MARGIN": MARGIN, "CLAIM_MARGIN": 0.03, "NO_RELOCK": True})
            self.trails = defaultdict(lambda: deque(maxlen=24))
            self.sg3_calls = 0
        if self.sg >= 5:
            from module_sg5.algo_a import NofM                                   # SG-5 (module_sg5)
            from module_sg5.interface import Observation
            self.Obs = Observation
            self.decider = NofM(sorted(self.rec.gallery), T=0.8, N=20, window=60.0)
            self.next_sg5, self.t0 = -1e9, None

    # ---------------------------------------------------------------- stages
    def top2(self, q):
        sc = np.array([float(np.max(e @ q)) for _, e in self.gal])
        o = np.argsort(sc)[::-1]
        return self.gal[o[0]][0], float(sc[o[0]]), float(sc[o[1]]) if len(o) > 1 else -1.0

    def timed(self, key, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        self.ms[key].append((time.perf_counter() - t) * 1000)
        return out

    def step(self, fid, t, frame):
        faces = self.timed("SG-1 detect", self.sg1, frame)
        view = {"faces": faces}
        if self.sg == 2:
            res = self.timed("SG-2 align", self.sg2q.process_frame, frame, faces, self.sg2_cfg, fid, t)["results"]
            for f, r in zip(faces, res):
                self.reasons["accepted" if r["accept"] else r["reason"]] += 1
                if r["accept"] and r["face"] is not None:
                    self.aligned.appendleft(r["face"])
            view["sg2"] = res
        elif self.sg == 3:
            res = self.timed("SG-2 align", self.sg2q.process_frame, frame, faces, self.sg2_cfg, fid, t)["results"]
            t3 = time.perf_counter()
            matches = []
            for f, r in zip(faces, res):
                if not r["accept"]:
                    continue
                best, score, second = self.top2(self.rec.embed(r["face"]))
                named = score >= ID_THR and score - second >= MARGIN
                matches.append((f, best if named else None, score, score - second))
                self.recent.appendleft((r["face"], best, score, named))
            self.ms["SG-3 recognise"].append((time.perf_counter() - t3) * 1000)
            view["sg3"] = matches
        elif self.sg >= 4:
            tr_ = self.tracker
            t4 = time.perf_counter()
            visible = tr_.step(faces)
            due = tr_.due(visible)
            self.ms["SG-4 track"].append((time.perf_counter() - t4) * 1000)
            res = self.timed("SG-2 align", self.sg2q.process_frame, frame, [faces[x.det_index] for x in due],
                             self.sg2_cfg, fid, t)["results"]
            t3 = time.perf_counter()
            for x, r in zip(due, res):
                if r["accept"]:
                    best, score, second = self.top2(self.rec.embed(r["face"]))
                    x.add_obs(best, score, tr_.f, tr_.p, second)
                    self.sg3_calls += 1
                else:
                    x.add_obs(None, None, tr_.f, tr_.p)
            tr_.resolve_conflicts()
            self.ms["SG-3 recognise"].append((time.perf_counter() - t3) * 1000)
            for x in visible:
                x1, y1, x2, y2 = x.box
                self.trails[x.tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
            view["tracks"] = visible
            if self.sg >= 5:
                t5 = time.perf_counter()
                self.t0 = t if self.t0 is None else self.t0
                if t >= self.next_sg5 - 1e-6:                     # SG-5 gets exactly 2 observations per second
                    obs = [self.Obs(t, x.tid, x.sid if x.locked else self.UNKNOWN, x.confidence()) for x in visible]
                    self.decider.update(t, obs)
                    self.next_sg5 = max(self.next_sg5 + 0.5, t)
                self.ms["SG-5 decide"].append((time.perf_counter() - t5) * 1000)
        return view

    # ---------------------------------------------------------------- drawing
    def render(self, t, frame, view):
        s = VW / frame.shape[1]
        vid = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
        canvas = np.full((HEAD + VH, VW + PW, 3), BG, np.uint8)
        sc = lambda b: tuple(int(v * s) for v in b)                                   # frame -> canvas pixels
        draw = getattr(self, f"draw_sg{min(self.sg, 6)}")
        draw(vid, canvas[HEAD:, VW:], view, sc, t)
        canvas[HEAD:, :VW] = vid
        title, sub = TITLES[self.sg]
        text(canvas, title, (24, 40), 1.0, INK, 2, FONT_B)
        text(canvas, sub, (24, 70), 0.55, SOFT)
        self.n += 1
        fps = self.n / max(1e-6, time.perf_counter() - self.wall0)
        text(canvas, f"CR #29  {clock(t)}", (VW + PW - 300, 40), 0.65, INK, 1, FONT_B)
        text(canvas, f"{fps:4.1f} frames/s on this machine", (VW + PW - 300, 70), 0.5, SOFT)
        return canvas

    def panel_title(self, p, s, y=40):
        text(p, s, (20, y), 0.7, INK, 1, FONT_B)

    def stat(self, p, label, value, y, col=INK):
        text(p, value, (20, y), 1.1, col, 2, FONT_B)
        text(p, label, (20, y + 26), 0.5, SOFT)

    def draw_sg1(self, vid, p, view, sc, t):
        faces = view["faces"]
        for f in faces:
            x, y, w, h = f["box"]
            x1, y1, x2, y2 = sc((x, y, x + w, y + h))
            cv2.rectangle(vid, (x1, y1), (x2, y2), BLUE, 2)
            text(vid, f"{f['det_conf']:.2f}", (x1, max(12, y1 - 4)), 0.4, BLUE)
        p[:] = PANEL
        self.panel_title(p, "This frame")
        widths = sorted(f["box"][2] for f in faces) or [0]
        self.stat(p, "faces found", str(len(faces)), 110, BLUE)
        self.stat(p, "median face width (full frame)", f"{int(np.median(widths))} px", 200)
        conf = [f["det_conf"] for f in faces] or [0]
        self.stat(p, "median detector confidence", f"{np.median(conf):.2f}", 290)
        self.stat(p, "detector time per frame", f"{np.mean(self.ms['SG-1 detect']):.0f} ms", 380)
        self.panel_title(p, "Confidence of each face", 470)
        hist, _ = np.histogram(conf, bins=10, range=(0, 1))
        for i, v in enumerate(hist):
            hgt = int(160 * v / max(1, hist.max()))
            cv2.rectangle(p, (20 + i * 38, 660 - hgt), (50 + i * 38, 660), BLUE, -1)
        text(p, "0", (20, 685), 0.45, SOFT)
        text(p, "1.0", (370, 685), 0.45, SOFT)
        text(p, "Output to SG-2: box [x, y, w, h] + confidence", (20, 710), 0.42, SOFT)

    def draw_sg2(self, vid, p, view, sc, t):
        short = {"too_small": "small", "low_det_conf": "low conf", "no_landmarks": "no points", "illumination": "light",
                 "align_failed": "align", "bad_input": "bad"}
        for f, r in zip(view["faces"], view["sg2"]):
            x, y, w, h = f["box"]
            x1, y1, x2, y2 = sc((x, y, x + w, y + h))
            col = GREEN if r["accept"] else RED
            cv2.rectangle(vid, (x1, y1), (x2, y2), col, 2)
            if r["accept"]:
                lm = r.get("landmarks")
                for lx, ly in ([] if lm is None else lm):
                    cv2.circle(vid, sc((lx, ly)), 2, AMBER, -1)
            else:
                text(vid, short.get(r["reason"], r["reason"]), (x1, max(12, y1 - 4)), 0.4, RED)
        p[:] = PANEL
        self.panel_title(p, "Decisions so far")
        tot = max(1, sum(self.reasons.values()))
        order = ["accepted", "pose", "blurry", "too_small", "illumination", "no_landmarks", "low_det_conf"]
        for i, k in enumerate(order):
            v = self.reasons.get(k, 0)
            y = 70 + i * 34
            text(p, k.replace("_", " "), (20, y + 16), 0.5, INK if k == "accepted" else SOFT)
            cv2.rectangle(p, (170, y + 2), (170 + int(200 * v / tot), y + 22), GREEN if k == "accepted" else RED, -1)
            text(p, f"{100 * v / tot:.0f}%", (178 + int(200 * v / tot), y + 18), 0.45, INK)
        self.panel_title(p, "Aligned faces sent to SG-3", 340)
        for i, face in enumerate(list(self.aligned)[:12]):
            r_, c_ = divmod(i, 4)
            tile = cv2.resize(face, (88, 88))
            p[360 + r_ * 96:448 + r_ * 96, 20 + c_ * 96:108 + c_ * 96] = tile
        text(p, "112x112, eyes and mouth on fixed points", (20, 660), 0.45, SOFT)
        text(p, f"SG-2 time per frame: {np.mean(self.ms['SG-2 align']):.0f} ms", (20, 690), 0.5, INK)

    def draw_sg3(self, vid, p, view, sc, t):
        for f, sid, score, lead in view["sg3"]:
            x, y, w, h = f["box"]
            x1, y1, x2, y2 = sc((x, y, x + w, y + h))
            col = GREEN if sid else GREY
            cv2.rectangle(vid, (x1, y1), (x2, y2), col, 2)
            tag(vid, f"{self.names.get(sid, sid)} {score:.2f}" if sid else f"unknown {score:.2f}", x1, y1, col, 0.42)
        p[:] = PANEL
        self.panel_title(p, "Latest matches")
        text(p, "captured   enrolled   best match", (20, 66), 0.45, SOFT)
        for i, (face, sid, score, named) in enumerate(self.recent):
            y = 80 + i * 82
            p[y:y + 64, 20:84] = cv2.resize(face, (64, 64))
            if sid in self.enroll:
                p[y:y + 64, 104:168] = self.enroll[sid]
            text(p, self.names.get(sid, sid)[:16], (184, y + 22), 0.5, INK if named else SOFT)
            cv2.rectangle(p, (184, y + 36), (184 + int(200 * max(0, score)), y + 50), GREEN if named else GREY, -1)
            text(p, f"{score:.2f}" + ("" if named else "  not named"), (184, y + 72), 0.42, SOFT)
        text(p, f"A name needs score >= {ID_THR} and a {MARGIN} lead", (20, 670), 0.42, SOFT)
        text(p, "One frame alone is noisy: SG-4 combines frames", (20, 696), 0.42, SOFT)

    def draw_tracks(self, vid, light=False):
        for x in self.view_tracks:
            x1, y1, x2, y2 = (int(v * VW / self.frame_w) for v in x.box)
            col = TRACK_COLOURS[x.tid % len(TRACK_COLOURS)]
            if x.locked:
                state_col, label = GREEN, f"T{x.tid} {self.names.get(x.sid, x.sid)}"
            elif x.not_enrolled:
                state_col, label = GREY, f"T{x.tid} not enrolled"
            else:
                state_col, label = AMBER, f"T{x.tid} checking {min(x.n_obs, 3)}/3"
            if not light:
                pts = [(int(px * VW / self.frame_w), int(py * VW / self.frame_w)) for px, py in self.trails[x.tid]]
                for a_, b_ in zip(pts, pts[1:]):
                    cv2.line(vid, a_, b_, col, 2, cv2.LINE_AA)
            cv2.rectangle(vid, (x1, y1), (x2, y2), state_col, 1 if (light and x.not_enrolled) else 2)
            if not (light and x.not_enrolled):                 # light mode: strangers get a plain grey box
                tag(vid, label, x1, y1, state_col, 0.42)

    def draw_sg4(self, vid, p, view, sc, t):
        self.draw_tracks(vid)
        tr_ = self.tracker
        vis = view["tracks"]
        p[:] = PANEL
        self.panel_title(p, "Tracks")
        self.stat(p, "faces followed right now", str(len(vis)), 110, BLUE)
        self.stat(p, "names locked right now", str(sum(x.locked for x in vis)), 200, GREEN)
        self.stat(p, "tracks confirmed so far", str(tr_.stats["confirmed_tracks"]), 290)
        saved = 1 - self.sg3_calls / max(1, tr_.stats["detections"])
        self.stat(p, "recognition calls skipped (locked faces)", f"{100 * saved:.0f}%", 380)
        self.stat(p, "name conflicts resolved", str(tr_.stats["conflicts_resolved"]), 470)
        text(p, "Yellow: checking, 3 agreeing results to lock", (20, 600), 0.45, AMBER)
        text(p, "Green: name locked", (20, 630), 0.45, GREEN)
        text(p, "Grey: not enrolled, never named", (20, 660), 0.45, GREY)
        text(p, "Lines: where each face moved", (20, 690), 0.45, SOFT)

    def draw_sg5(self, vid, p, view, sc, t):
        self.draw_tracks(vid, light=True)
        d = self.decider
        p[:] = PANEL
        present = sum(x.status == "Present" for x in d.d.values())
        text(p, f"{present}", (20, 56), 1.4, GREEN, 2, FONT_B)
        text(p, f"present of {len(d.d)} enrolled", (20 + 30 * len(str(present)), 50), 0.55, SOFT)
        text(p, "confident sightings in the last 60 s (20 = present)", (20, 84), 0.42, SOFT)
        rows = sorted(d.d.items(), key=lambda kv: (kv[1].status != "Present", -len(d.hits[kv[0]]),
                                                    kv[1].decision_time or 1e9))[:15]
        for i, (sid, dec) in enumerate(rows):
            y = 100 + i * 40
            hits = len(d.hits[sid])
            col = GREEN if dec.status == "Present" else (AMBER if hits else GREY)
            text(p, self.names.get(sid, sid)[:15], (20, y + 22), 0.5, INK if hits or dec.status == "Present" else SOFT)
            cv2.rectangle(p, (190, y + 8), (330, y + 26), (80, 62, 44), -1)
            cv2.rectangle(p, (190, y + 8), (190 + int(140 * min(1, hits / d.N)), y + 26), col, -1)
            if dec.status == "Present":
                text(p, f"Present {clock(dec.decision_time)[3:]}", (338, y + 23), 0.36, GREEN)
            else:
                text(p, f"{hits}/20", (338, y + 23), 0.42, SOFT)

    def draw_sg6(self, vid, p, view, sc, t):
        self.draw_tracks(vid, light=True)
        p[:] = PANEL
        self.panel_title(p, "Time per frame, by stage")
        keys = ["SG-1 detect", "SG-4 track", "SG-2 align", "SG-3 recognise", "SG-5 decide"]
        cols = [BLUE, (141, 214, 245), (180, 141, 245), (141, 245, 196), (245, 141, 200)]
        vals = [float(np.mean(self.ms[k])) if self.ms[k] else 0.0 for k in keys]
        tot = max(1e-6, sum(vals))
        x0 = 20
        for v, c in zip(vals, cols):                                   # one stacked bar = one frame
            w = int(380 * v / tot)
            cv2.rectangle(p, (x0, 64), (x0 + w, 100), c, -1)
            x0 += w
        for i, (k, v, c) in enumerate(zip(keys, vals, cols)):
            y = 140 + i * 40
            cv2.rectangle(p, (20, y), (38, y + 18), c, -1)
            text(p, k, (50, y + 15), 0.5, INK)
            text(p, f"{v:6.1f} ms", (290, y + 15), 0.5, INK)
        self.stat(p, "total per frame", f"{tot:.0f} ms", 390, BLUE)
        rss = psutil.Process().memory_info().rss / 2 ** 30
        self.stat(p, "memory used by this program", f"{rss:.2f} GB", 480)
        present = sum(x.status == "Present" for x in self.decider.d.values())
        self.stat(p, "students marked present", f"{present} / {len(self.decider.d)}", 570, GREEN)
        text(p, "On the Jetson: 133 ms per frame (GPU)", (20, 680), 0.45, SOFT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sg", type=int, required=True, choices=range(1, 7))
    ap.add_argument("--video", default=str(VIDEO))
    ap.add_argument("--start", type=float, default=2100, help="seconds into the lecture (2100 = 12:30)")
    ap.add_argument("--duration", type=float, default=None, help="seconds of video (default 45, 90 for SG-5/6)")
    ap.add_argument("--every", type=int, default=5, help="use every Nth frame (25 fps / 5 = 5 frames per second)")
    ap.add_argument("--ids", action="store_true", help="show coded student IDs instead of names")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--record", default="", help="also save what the window shows as an MP4 (plays at real speed)")
    ap.add_argument("--no-window", action="store_true", help="no window (with --record: just make the video)")
    a = ap.parse_args()
    dur = a.duration or (90 if a.sg >= 5 else 45)

    print(f"loading {TITLES[a.sg][0]} ...", flush=True)
    demo = Demo(a)
    frames = Frames(a.video, a.start, dur, a.every)
    win, show = TITLES[a.sg][0], not a.no_window
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        sw, sh = screen_size()                              # dock on the right half of the screen, beside VS Code
        ww = sw // 2
        wh = int(ww * (HEAD + VH) / (VW + PW))
        cv2.resizeWindow(win, ww, wh)
        cv2.moveWindow(win, sw - ww, max(0, (sh - wh) // 2 - 20))
    writer = None
    if a.record:
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), frames.fps / a.every, (VW + PW, HEAD + VH))
    last, quit_ = None, False
    while True:
        item = frames.read()
        if item is None:
            if a.loop:
                frames.rewind()
                continue
            break
        fid, t, frame = item
        demo.frame_w = frame.shape[1]
        view = demo.step(fid, t, frame)
        demo.view_tracks = view.get("tracks", [])
        last = demo.render(t, frame, view)
        if writer is not None:
            writer.write(last)
        if show:
            cv2.imshow(win, last)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                quit_ = True
                break
    if writer is not None:
        writer.release()
        print(f"saved {a.record}", flush=True)
    if show and last is not None and not quit_:          # hold the last frame until q
        text(last, "end of clip - press q", (24, HEAD + VH - 20), 0.7, INK, 2, FONT_B)
        cv2.imshow(win, last)
        while cv2.waitKey(100) & 0xFF not in (ord("q"), 27):
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
