"""SG-6: RollCall.ai for one classroom on one Jetson, our own code end to end.

Each frame is uploaded to the GPU once and stays there through SG-1 -> SG-2 -> SG-3; only boxes, landmarks and
scores come back to the CPU for SG-4 (tracking + identity lock) and SG-5 (attendance).

    python industry/sg6_run.py --source lecture.mp4 --start 2100 --duration 180      # recorded video
    python industry/sg6_run.py                                                       # live: $ROLLCALL_STREAM
    python industry/sg6_run.py --show                                                # + live view on the monitor

Writes attendance.csv / attendance.json (every 30 s and at the end) and summary.json into --out.
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sg1_detect import FaceDetector  # noqa: E402
from sg2_align import FaceAligner  # noqa: E402
from sg3_recognise import GALLERY, STAFF, Recogniser  # noqa: E402
from sg4_track import FaceTracker  # noqa: E402
from sg5_decide import Attendance  # noqa: E402

BIN_S = 10                                  # timeline resolution for the end-of-class report


def face_crop(frame, box, size=160):
    """Square crop around a track box (+40% margin) for the report; only ever called for recognised people."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * 1.4
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    crop = frame[b:int(cy + side / 2), a:int(cx + side / 2)]
    return cv2.imencode(".jpg", cv2.resize(crop, (size, size)), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def save_evidence(out, evidence, seen_bins, t0, t, live, names):
    """timeline.json + evidence/*.jpg; called every 30 s (the dashboard reads them live) and at the end."""
    (out / "evidence").mkdir(exist_ok=True)
    ev = {}
    for sid, (score, te, jpg) in evidence.items():
        fname = sid.replace(":", "_") + ".jpg"
        (out / "evidence" / fname).write_bytes(jpg)
        ev[sid] = {"file": fname, "score": round(score, 3), "t": round(te, 1), "name": names.get(sid, sid)}
    (out / "timeline.json").write_text(json.dumps({"bin_s": BIN_S, "start": t0, "end": t, "live": live, "evidence": ev,
                                                   "seen": {k: sorted(v) for k, v in seen_bins.items()}}))


GREEN, YELLOW, GREY, BLUE = (60, 200, 60), (0, 210, 255), (170, 170, 170), (255, 160, 40)


class FileFrames:
    """Recorded video: every Nth frame between start and start + duration; timestamp = frame / fps."""

    def __init__(self, path, every, start, duration):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.i = int(round(start * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.i)
        self.end = self.i + duration * self.fps if duration else None
        self.every, self.drops = every, 0

    def read(self):
        while self.end is None or self.i < self.end:
            if not self.cap.grab():
                return None
            i, self.i = self.i, self.i + 1
            if i % self.every == 0:
                ok, frame = self.cap.retrieve()
                if ok:
                    return i / self.fps, frame
        return None


class ReplayFrames:
    """A recording played like a live camera: a thread decodes at the video's own speed and keeps only the newest
    frame, so a slow pipeline skips frames exactly as it would on the classroom stream (rehearsals, demos).
    timestamp = seconds since the replay started."""

    def __init__(self, path, start, duration):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * self.fps)))
        self.n_end = int(duration * self.fps) if duration else None
        self.frame, self.n, self.done, self.stop, self.drops = None, 0, False, False, 0
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        t0 = time.perf_counter()
        while not self.stop and (self.n_end is None or self.n < self.n_end):
            ok, frame = self.cap.read()
            if not ok:
                break
            with self.cond:
                self.frame, self.n = frame, self.n + 1
                self.cond.notify()
            lag = t0 + self.n / self.fps - time.perf_counter()     # hold the video's own pace
            if lag > 0:
                time.sleep(lag)
        with self.cond:
            self.done = True
            self.cond.notify()

    def read(self, last=[0]):
        with self.cond:
            self.cond.wait_for(lambda: self.n != last[0] or self.done, timeout=30)
            if self.n == last[0]:
                return None
            last[0] = self.n
            return self.n / self.fps, self.frame


class CsiFrames:
    """Jetson CSI ribbon camera (e.g. IMX219). It outputs raw Bayer, which OpenCV cannot read, and this OpenCV has no
    GStreamer, so NVIDIA's camera pipeline (nvarguscamerasrc: debayer + ISP on the Jetson) runs as its own process
    and writes BGR frames to a pipe; a thread keeps only the newest frame, like LiveFrames."""

    def __init__(self, sensor=0, w=1280, h=720, fps=30):
        import subprocess
        self.w, self.h, self.size = w, h, w * h * 3
        caps = f"video/x-raw(memory:NVMM),width={w},height={h},framerate={fps}/1"
        self.proc = subprocess.Popen(["gst-launch-1.0", "-q", "nvarguscamerasrc", f"sensor-id={sensor}", "!", caps, "!",
                                      "nvvidconv", "!", "video/x-raw,format=BGRx", "!", "videoconvert", "!",
                                      "video/x-raw,format=BGR", "!", "fdsink", "fd=1"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.frame, self.n, self.drops, self.t0, self.stop = None, 0, 0, time.time(), False
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        buf = bytearray(self.size)
        view = memoryview(buf)
        while not self.stop:
            got = 0
            while got < self.size:
                k = self.proc.stdout.readinto(view[got:])
                if not k:
                    self.stop = True
                    break
                got += k
            if got < self.size:
                break
            frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3).copy()      # own, writable copy
            with self.cond:
                self.frame, self.n = frame, self.n + 1
                self.cond.notify()
        with self.cond:
            self.cond.notify()

    def read(self, last=[0]):
        with self.cond:
            self.cond.wait_for(lambda: self.n != last[0] or self.stop, timeout=30)
            if self.n == last[0]:
                return None
            last[0] = self.n
            return time.time() - self.t0, self.frame

    def close(self):
        self.stop = True
        self.proc.terminate()


class LiveFrames:
    """Network camera: a thread keeps only the newest frame (a slow loop skips frames instead of falling behind)
    and reconnects every 2 s if the stream drops. No frame for 30 s -> read() returns None and the run ends."""

    def __init__(self, source):
        self.source = int(source) if str(source).isdigit() else source
        self.frame, self.n, self.drops, self.t0, self.stop = None, 0, 0, time.time(), False
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap = None
        while not self.stop:
            if cap is None:
                cap = cv2.VideoCapture(self.source)
                if isinstance(self.source, int):                      # USB webcam: ask for 720p MJPG (default is 480p)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                if not cap.isOpened():
                    cap = None
                    time.sleep(2)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap, self.drops = None, self.drops + 1
                print(f"[stream] dropped, reconnecting (drop #{self.drops})", flush=True)
                time.sleep(2)
                continue
            with self.cond:
                self.frame, self.n = frame, self.n + 1
                self.cond.notify()

    def read(self, last=[0]):
        with self.cond:
            self.cond.wait_for(lambda: self.n != last[0], timeout=30)
            if self.n == last[0]:
                return None
            last[0] = self.n
            return time.time() - self.t0, self.frame


def write_attendance(out, att, names, t, roster):
    rows = sorted(({"name": names.get(s, s), "student_id": s, **d} for s, d in att.items()), key=lambda r: r["name"])
    rows += sorted(({"name": n, "student_id": s, "status": "Not enrolled (no usable photo)"}
                    for s, n in names.items() if s not in roster and not s.startswith("staff:")), key=lambda r: r["name"])
    (out / "attendance.json").write_text(json.dumps({"session_time_s": round(t, 1), "students": rows}, indent=1))
    with open(out / "attendance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["name", "student_id", "status", "first_seen", "last_seen", "decision_time", "confident_s"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def draw(frame, tracks, names, present, enrolled, t, fps):
    """Box per face with a filled name tag on top: green = enrolled student, blue = staff, grey = not enrolled,
    yellow = still checking. Sizes scale with the frame, so a 720p webcam and the 1440p classroom camera both read."""
    if not frame.flags.writeable:                                    # some camera paths hand out read-only buffers
        frame = frame.copy()
    fs = max(0.55, max(frame.shape[:2]) / 1900)                     # font scale
    th = max(1, round(fs * 2))
    for tr in tracks:
        x1, y1, x2, y2 = map(int, tr.box)
        staff = tr.locked and tr.sid.startswith("staff:")
        col, label = ((BLUE, "Staff: " + names.get(tr.sid, tr.sid)) if staff else
                      (GREEN, names.get(tr.sid, tr.sid)) if tr.locked else
                      (GREY, "not enrolled") if tr.not_enrolled else (YELLOW, "checking"))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, th)
        (w, h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        top = max(0, y1 - h - base - 6)
        cv2.rectangle(frame, (x1, top), (x1 + w + 8, top + h + base + 6), col, -1)
        cv2.putText(frame, label, (x1 + 4, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th, cv2.LINE_AA)
    bar = int(40 * fs / 0.7)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], bar), (20, 20, 20), -1)
    cv2.putText(frame, f"RollCall.ai   present {present}/{enrolled}   {fps:4.1f} FPS", (10, int(bar * 0.7)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=os.environ.get("ROLLCALL_STREAM"),
                    help="video file, stream URL, webcam index (0), or csi / csi1 for a Jetson ribbon camera")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--every", type=int, default=5, help="video file: every Nth frame (25 fps / 5 = 5 fps)")
    ap.add_argument("--gallery", default=str(GALLERY))
    ap.add_argument("--staff", default=str(STAFF), help="staff gallery (named on screen, never in attendance); '' = none")
    ap.add_argument("--staff-names", default="", help="comma-separated staff to load for this class (instructor, lab "
                    "engineers); empty = no staff. Loading all 142 caused false staff matches on students")
    ap.add_argument("--out", default="runs/industry")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--title", default="Class", help="course name for the dashboard, e.g. 'CS-477 Computer Vision'")
    ap.add_argument("--room", default="")
    ap.add_argument("--date", default="", help="session date YYYY-MM-DD (default today; give it for recordings)")
    ap.add_argument("--clock", default="", help="wall-clock start HH:MM (default now; give it for recordings)")
    # Open-set settings (people in the room who are not enrolled must stay unnamed). Chosen on 17 Dec from the CR #29
    # demo clip: wrong names (a non-enrolled face landing on its closest enrolled look-alike) scored ~0.30-0.41 with a
    # 0.02-0.06 lead over the runner-up; clear matches scored 0.43-0.57 with a 0.07-0.19 lead.
    ap.add_argument("--id-thr", type=float, default=0.40, help="SG-4: mean score a name needs before it locks")
    ap.add_argument("--frame-margin", type=float, default=0.08,
                    help="SG-4: mean (best - runner-up) score a name needs before it locks; rejects look-alike strangers")
    ap.add_argument("--claim-margin", type=float, default=0.03,
                    help="SG-4: two faces claim one student; the winner must lead by this much, else neither keeps it")
    ap.add_argument("--allow-relock", action="store_true", help="SG-4: a face that lost a name conflict may take another name")
    ap.add_argument("--imgsz", type=int, default=1280, help="SG-1 input size: 1280 for the classroom camera, 640 for a webcam")
    ap.add_argument("--fullscreen", action="store_true", help="with --show: full-screen window")
    ap.add_argument("--realtime", action="store_true", help="video file: play it at its own speed like a live camera")
    ap.add_argument("--preview", default="", help="keep writing the annotated frame to this JPEG (dashboard live view)")
    ap.add_argument("--save-every", type=float, default=30.0, help="seconds between attendance/evidence writes")
    ap.add_argument("--demo", action="store_true", help="mark the session as a demo (kept out of the course register)")
    a = ap.parse_args()
    if not a.source:
        ap.error("give --source or set ROLLCALL_STREAM")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    now = time.localtime()
    (out / "evidence").mkdir(exist_ok=True)
    from sg6_report import enrollment_faces                  # each session folder carries its own enrollment photos
    cache, npz = Path(a.gallery) / "_enroll_faces", Path(a.gallery) / "sface_gallery.npz"   # local, git-ignored
    if not cache.is_dir() or cache.stat().st_mtime < npz.stat().st_mtime:   # rebuilt when the gallery changes
        cache.mkdir(exist_ok=True)
        for sid, jpg in enrollment_faces(a.gallery).items():
            (cache / f"enroll_{sid}.jpg").write_bytes(jpg)
        os.utime(cache)
    for f in cache.glob("enroll_*.jpg"):
        (out / "evidence" / f.name).write_bytes(f.read_bytes())
    (out / "session.json").write_text(json.dumps({"title": a.title, "room": a.room,
                                                  "date": a.date or time.strftime("%Y-%m-%d", now),
                                                  "clock": a.clock or time.strftime("%H:%M", now),
                                                  **({"demo": True} if a.demo else {})}))
    stop_file = out / "STOP"                                 # the dashboard's Stop button creates it
    stop_file.unlink(missing_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keep = None
    lookup = Path(a.staff) / "student_lookup.private.json" if a.staff else None
    if lookup and lookup.exists():
        wanted = [w.strip().lower() for w in a.staff_names.split(",") if w.strip()]
        staff_ids = {k: v.get("source_label", k) for k, v in json.loads(lookup.read_text()).items()}
        keep = {k for k, n in staff_ids.items() if any(w in n.lower() for w in wanted)}
        missing = [w for w in wanted if not any(w in n.lower() for n in staff_ids.values())]
        if missing:
            ap.error(f"--staff-names not found in the staff gallery: {missing}")
    sg1, sg2, sg3 = FaceDetector(imgsz=a.imgsz, device=dev), FaceAligner(device=dev), Recogniser(a.gallery, a.staff or None, keep, device=dev)
    tracker, att = FaceTracker({"ID_THR": a.id_thr, "FRAME_MARGIN": a.frame_margin,
                                 "CLAIM_MARGIN": a.claim_margin, "NO_RELOCK": not a.allow_relock}), Attendance(sg3.students)
    names = {}
    for folder, prefix in ((a.gallery, ""), (a.staff, "staff:")):
        lookup = Path(folder) / "student_lookup.private.json" if folder else None
        if lookup and lookup.exists():
            names.update({prefix + k: v.get("source_label", k) for k, v in json.loads(lookup.read_text()).items()})
    live = not Path(str(a.source)).is_file()
    frames = (CsiFrames(int(a.source[4:] or 0)) if str(a.source).startswith("csi") else LiveFrames(a.source) if live else ReplayFrames(a.source, a.start, a.duration) if a.realtime
              else FileFrames(a.source, a.every, a.start, a.duration))
    print(f"RollCall industry: {len(sg3.students)} students, {len(sg3.ids) - len(sg3.students)} staff, {'live' if live else 'file'} input, device {dev}", flush=True)

    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    ms = {k: [] for k in ("upload", "sg1", "sg4", "sg2", "sg3", "sg5", "total")}
    n, t, last_save, peak = 0, 0.0, 0.0, 0
    staff_seen = {}                                     # staff id -> frames locked (for the summary)
    evidence, seen_bins, t0 = {}, {}, None              # best captured face per person; 10-s slots they were seen in
    proc, wall0 = psutil.Process(), time.perf_counter()
    try:
        while (item := frames.read()) is not None:
            t, frame = item
            c = [time.perf_counter()]
            fg = torch.from_numpy(frame).to(dev)
            sync(); c.append(time.perf_counter())
            faces = sg1(fg)
            sync(); c.append(time.perf_counter())
            visible = tracker.step(faces)
            due = tracker.due(visible)
            c.append(time.perf_counter())
            res, aligned = sg2(fg, [faces[tr.det_index] for tr in due])
            sync(); c.append(time.perf_counter())
            t0 = t if t0 is None else t0
            matches = iter(sg3(aligned))
            for tr, r in zip(due, res):
                if r["accept"]:
                    best, score, second = next(matches)
                    tr.add_obs(best, score, tracker.f, tracker.p, second)
                    tr.quality = r["quality"]
                    if tr.locked and best == tr.sid and score > evidence.get(best, (-1.0,))[0]:
                        evidence[best] = (score, t, face_crop(frame, tr.box))   # evidence for the report
                else:
                    tr.add_obs(None, None, tracker.f, tracker.p)
            tracker.resolve_conflicts()
            c.append(time.perf_counter())
            att.update(t, [(tr.sid, tr.confidence()) for tr in visible if tr.locked])
            for tr in visible:
                if tr.locked:
                    seen_bins.setdefault(tr.sid, set()).add(int((t - t0) // BIN_S))
                if tr.locked and tr.sid.startswith("staff:"):
                    staff_seen[tr.sid] = staff_seen.get(tr.sid, 0) + 1
            c.append(time.perf_counter())
            for k, d in zip(ms, np.diff(c).tolist() + [c[-1] - c[0]]):
                ms[k].append(d * 1000)
            n += 1
            peak = max(peak, proc.memory_info().rss)
            fps = n / (time.perf_counter() - wall0)
            present = sum(d["status"] == "Present" for d in att.d.values())
            if t - last_save >= a.save_every:
                write_attendance(out, att.d, names, t, att.d)
                save_evidence(out, evidence, seen_bins, t0, t, live=True, names=names)
                last_save = t
                print(f"t={t:7.1f}s  {fps:5.1f} FPS  present {present}/{len(att.d)}", flush=True)
            if a.show or a.preview:
                vis = draw(frame, visible, names, present, len(att.d), t, fps)
                if a.preview:                                     # write then rename: the reader never sees half a JPEG
                    small = cv2.resize(vis, (1280, round(vis.shape[0] * 1280 / vis.shape[1])), interpolation=cv2.INTER_AREA)
                    tmp = Path(a.preview).with_suffix(".tmp")
                    tmp.write_bytes(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                    os.replace(tmp, a.preview)
                if a.show:
                    if n == 1:
                        cv2.namedWindow("RollCall.ai", cv2.WINDOW_NORMAL)
                        cv2.resizeWindow("RollCall.ai", 1280, round(1280 * vis.shape[0] / vis.shape[1]))
                    cv2.imshow("RollCall.ai", vis)
                    if a.fullscreen and n == 2:                      # after the window exists, or some desktops ignore it
                        cv2.setWindowProperty("RollCall.ai", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if stop_file.exists():
                break
    except KeyboardInterrupt:
        pass
    finally:
        frames.stop = True
        if hasattr(frames, "close"):
            frames.close()
        final = att.final()
        write_attendance(out, final, names, t, final)
        save_evidence(out, evidence, seen_bins, t0, t, live=False, names=names)
        wall = time.perf_counter() - wall0
        stat = lambda v: {"mean": round(float(np.mean(v[1:] or v)), 2), "p95": round(float(np.percentile(v[1:] or v, 95)), 2)} if v else None
        summary = {"source": "live" if live else Path(a.source).name, "frames": n, "every": a.every, "device": str(dev), "id_thr": a.id_thr, "frame_margin": a.frame_margin,
                   "claim_margin": a.claim_margin, "no_relock": not a.allow_relock,
                   "fps_end_to_end": round(n / wall, 2) if wall else None, "ms_per_frame": {k: stat(v) for k, v in ms.items()},
                   "detections": tracker.stats["detections"], "tracks_confirmed": tracker.stats["confirmed_tracks"],
                   "stream_drops": frames.drops, "peak_rss_mb": round(peak / 2 ** 20),
                   "attendance": {s: sum(d["status"] == s for d in final.values()) for s in ("Present", "Uncertain", "Absent")},
                   "enrolled": len(final),
                   "staff_seen": {names.get(k, k): v for k, v in sorted(staff_seen.items(), key=lambda kv: -kv[1])}}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # outputs are written; skip interpreter teardown (camera threads aborted it on the Jetson)
