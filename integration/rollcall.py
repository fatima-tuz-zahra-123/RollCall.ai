"""RollCall.ai: the whole attendance system in one program (SG-1 -> SG-2 -> SG-3 -> SG-4 -> SG-5 -> output).

    # recorded lecture (repeatable test): 3 minutes from 35:00, about 5 processed frames per second
    python integration/rollcall.py --source "lecture.mp4" --start 2100 --duration 180 --every 5 --save-video
    # live classroom stream: the address is read from the ROLLCALL_STREAM environment variable (never from git)
    python integration/rollcall.py --show
    # webcam
    python integration/rollcall.py --source 0 --show

Per processed frame:
    SG-1  YOLOv12n-face             -> face boxes + confidence
    SG-4  Kalman + Hungarian tracker -> track IDs; picks which tracks need recognising now
    SG-2  quality gate + alignment   -> 112x112 aligned face, or a reject reason   (only for those tracks)
    SG-3  SFace vs enrolled gallery  -> best match + score                          (only accepted faces)
    SG-4  identity evidence          -> locks a student ID to a track after 3 agreeing SG-3 calls
    SG-5  N-of-M decision            -> Present / Absent / Uncertain per enrolled student
Outputs in --out: attendance.csv/.json (rewritten every 30 s and at the end), tracks.jsonl (the SG-4 -> SG-5
records), summary.json (FPS, latency per module, memory), annotated.mp4 with --save-video.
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

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "integration", REPO / "module_sg2"):
    sys.path.insert(0, str(p))
import sg2_quality  # noqa: E402
from module_sg4.tracker import FaceTracker, UNKNOWN  # noqa: E402
from module_sg5.algo_a import NofM  # noqa: E402
from module_sg5.algo_b import EvidenceAccum  # noqa: E402
from module_sg5.interface import Observation  # noqa: E402
from sg1_adapter import DEFAULT_WEIGHTS  # noqa: E402
import sface_gpu as sface_gpu_mod  # noqa: E402

GREEN, YELLOW, RED, GREY = (60, 200, 60), (0, 210, 255), (60, 60, 230), (170, 170, 170)
NO_PHOTO = "Not enrolled (no usable photo)"


class FileFrames:
    """Recorded video: every Nth frame between --start and --start + --duration. timestamp = frame / fps."""

    def __init__(self, path, every=1, start=0.0, duration=None):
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
            ok = self.cap.grab()
            if not ok:
                return None
            i, self.i = self.i, self.i + 1
            if i % self.every == 0:
                ok, frame = self.cap.retrieve()
                if ok:
                    return i, i / self.fps, frame
        return None


class LiveFrames:
    """Camera or network stream. A background thread keeps only the NEWEST frame, so a slow pipeline skips
    frames instead of falling behind the live feed; if the stream drops it reconnects every 2 s."""

    def __init__(self, source):
        self.source = int(source) if str(source).isdigit() else source
        self.frame, self.n, self.drops, self.t0 = None, 0, 0, time.time()
        self.cond, self.stop = threading.Condition(), False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap = None
        while not self.stop:
            if cap is None:
                cap = cv2.VideoCapture(self.source)
                if not cap.isOpened():
                    cap = None
                    time.sleep(2)
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                self.drops += 1
                print(f"[stream] dropped, reconnecting (drop #{self.drops})")
                time.sleep(2)
                continue
            with self.cond:
                self.frame, self.n = frame, self.n + 1
                self.cond.notify()

    def read(self, last=[0]):
        with self.cond:
            self.cond.wait_for(lambda: self.n != last[0] or self.stop, timeout=30)
            if self.n == last[0]:
                return None          # nothing for 30 s: give up, the caller writes the final attendance
            last[0] = self.n
            return self.n, time.time() - self.t0, self.frame


def load_names(gallery):
    """Pseudonymous student ID -> folder name, from SG-3's LOCAL lookup (never committed)."""
    p = Path(gallery) / "student_lookup.private.json"
    return {k: v.get("source_label", k) for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def write_attendance(out, decisions, names, t, not_enrolled_peak=0):
    """Enrolled students get Present / Absent / Uncertain. Class-list students with no usable
    enrollment photo are listed as not enrolled: the system cannot recognise them yet."""
    rows = [dict(student_id=s, name=names.get(s, s), **{k: v for k, v in d.to_dict().items() if k != "student_id"})
            for s, d in decisions.items()]
    rows += [dict(student_id=s, name=n, status=NO_PHOTO) for s, n in names.items() if s not in decisions]
    rows.sort(key=lambda r: r["name"])
    (out / "attendance.json").write_text(json.dumps({
        "session_time_s": round(t, 1), "class_list": len(rows), "enrolled": len(decisions),
        "not_enrolled_faces_peak": not_enrolled_peak,   # most not-enrolled faces seen in one frame
        "note": "Only students in the enrollment photo set can be recognised; every other face is not enrolled.",
        "students": rows}, indent=2))
    with open(out / "attendance.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "student_id", "status", "first_seen", "last_seen",
                                          "decision_time", "total_confident_time", "decision_confidence"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def draw(frame, tracks, names, decider, t, fps):
    out = frame.copy()
    th = max(1, round(max(frame.shape[:2]) / 900))
    for tr in tracks:
        x1, y1, x2, y2 = map(int, tr.box)
        if tr.locked:
            col, label = GREEN, names.get(tr.sid, tr.sid)
        elif tr.not_enrolled:
            col, label = GREY, "not enrolled"
        else:
            col, label = (YELLOW if tr.n_obs else RED), "checking"
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        cv2.putText(out, f"T{tr.tid} {label}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * th, col, th,
                    cv2.LINE_AA)
    present = sum(d.status == "Present" for d in decider.d.values())
    banner = (f"t={t:7.1f}s  {fps:4.1f} FPS  present {present}/{len(decider.roster)} enrolled  "
              f"not enrolled in view {sum(tr.not_enrolled for tr in tracks)}")
    cv2.rectangle(out, (0, 0), (out.shape[1], 34 * th), (20, 20, 20), -1)
    cv2.putText(out, banner, (10, 24 * th), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * th, (255, 255, 255), th, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=os.environ.get("ROLLCALL_STREAM"),
                    help="video file, camera index or stream URL (default: $ROLLCALL_STREAM)")
    ap.add_argument("--start", type=float, default=0, help="video file: start this many seconds in")
    ap.add_argument("--duration", type=float, default=None, help="video file: stop after this many seconds")
    ap.add_argument("--every", type=int, default=5, help="video file: process every Nth frame (25 fps / 5 = 5 fps)")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="SG-1 model: .pt, or a TensorRT .engine on the Jetson")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sg3-device", choices=("auto", "gpu", "cpu"), default="auto",
                    help="SFace embeddings: GPU batch (same model, needs onnx2torch) or SG-3's OpenCV CPU path")
    ap.add_argument("--gallery", default=str(REPO / "module_sg3" / "gallery_class"),
                    help="SG-3 gallery folder (sface_gallery.npz + private name lookup)")
    ap.add_argument("--sg2-config", default=str(REPO / "module_sg2" / "config" / "cctv_v3.json"))
    ap.add_argument("--id-thr", type=float, default=0.363, help="SG-4: mean score a name needs before it locks")
    ap.add_argument("--frame-margin", type=float, default=0.0,
                    help="SG-4: mean (best - runner-up) SG-3 score a name needs before it locks; rejects look-alike strangers")
    ap.add_argument("--claim-margin", type=float, default=0.0, help="SG-4: name conflict needs this lead, else nobody keeps it")
    ap.add_argument("--no-relock", action="store_true", help="SG-4: a face that lost a name conflict stays unnamed")
    ap.add_argument("--dump-sg3", action="store_true",
                    help="recognise every confirmed track on every frame and log each SG-3 result to sg3_calls.jsonl, "
                         "so integration/replay_identity.py can try other lock settings without re-running the video")
    ap.add_argument("--algo", choices=("A", "B"), default="A", help="SG-5: A = N-of-M (their pick), B = evidence")
    ap.add_argument("--sg5-hz", type=float, default=2.0,
                    help="observations per second given to SG-5 (its settings were tuned at 2; needs pipeline FPS >= this)")
    ap.add_argument("--out", default=str(REPO / "runs" / "rollcall"))
    ap.add_argument("--save-video", action="store_true", help="write annotated.mp4 (1280 wide)")
    ap.add_argument("--show", action="store_true", help="show the annotated video live (q to stop)")
    a = ap.parse_args()
    if not a.source:
        ap.error("give --source or set ROLLCALL_STREAM")

    from module_sg3.api import RecognitionService
    from module_sg3.sg3_core import load_config, make_recognizer
    from sg1_adapter import SG1Detector

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sg1 = SG1Detector(a.weights, imgsz=a.imgsz, device=a.device)
    sg2_cfg = sg2_quality.load_config(a.sg2_config)
    rec = make_recognizer("sface", {**load_config(), "gallery_dir": str(Path(a.gallery).resolve())})
    rec.load()                                           # SG-3's enrolled gallery (local, git-ignored)
    sg3 = RecognitionService(rec)
    sface_gpu = None
    if a.sg3_device != "cpu" and sface_gpu_mod.available():
        sface_gpu = sface_gpu_mod.SFaceGPU()
    elif a.sg3_device == "gpu":
        ap.error("--sg3-device gpu needs torch with CUDA and onnx2torch")
    print("SG-3 SFace on", "GPU (FP16 batch)" if sface_gpu else "CPU (OpenCV)")
    roster, names = sorted(rec.gallery), load_names(a.gallery)
    tracker = FaceTracker({"ID_THR": a.id_thr, "FRAME_MARGIN": a.frame_margin, "CLAIM_MARGIN": a.claim_margin,
                           "NO_RELOCK": a.no_relock, **({"RECOG_LOCKED": 1} if a.dump_sg3 else {})})
    dump = open(out / "sg3_calls.jsonl", "w") if a.dump_sg3 else None
    gal = [(sid, e) for sid, e in rec.gallery.items()]

    def top2(q):                                          # SG-3: best student, its score, runner-up score
        sc = np.array([float(np.max(e @ q)) for _, e in gal])
        o = np.argsort(sc)[::-1]
        return gal[o[0]][0], float(sc[o[0]]), float(sc[o[1]]) if len(o) > 1 else -1.0
    decider = NofM(roster, T=0.8, N=20, window=60.0) if a.algo == "A" else \
        EvidenceAccum(roster, T_min=0.7, tau=20.0, on_thr=12.0, off_thr=6.0)   # SG-5's best settings
    live = not Path(str(a.source)).is_file()
    frames = LiveFrames(a.source) if live else FileFrames(a.source, a.every, a.start, a.duration)

    proc, writer = psutil.Process(), None
    ms = {k: [] for k in ("sg1", "sg4", "sg2", "sg3", "sg5", "total")}
    n, t, t_start, last_save, peak_rss, sg2_calls, sg3_calls = 0, 0.0, None, 0.0, 0, 0, 0
    next_sg5, ne_peak = -1e9, 0
    log = open(out / "tracks.jsonl", "w")
    wall0 = time.perf_counter()
    try:
        while True:
            item = frames.read()
            if item is None:
                break
            fid, t, frame = item
            t_start = t if t_start is None else t_start
            c0 = time.perf_counter()
            faces = sg1(frame)                                                       # SG-1
            c1 = time.perf_counter()
            visible = tracker.step(faces)                                            # SG-4 tracking
            due = tracker.due(visible)
            c2 = time.perf_counter()
            res = sg2_quality.process_frame(frame, [faces[tr.det_index] for tr in due], sg2_cfg, fid, t)  # SG-2
            sg2_calls += len(due)
            c3 = time.perf_counter()
            ok = [(tr, r) for tr, r in zip(due, res["results"]) if r["accept"]]
            for tr, r in zip(due, res["results"]):
                if not r["accept"]:
                    tr.add_obs(None, None, tracker.f, tracker.p)                     # SG-2 reject: no evidence
            if sface_gpu:                                                            # SG-3: one GPU batch per frame
                embs = sface_gpu.embed([r["face"] for _, r in ok])
            else:
                embs = [rec.embed(r["face"]) for _, r in ok]
            matches = [top2(q) for q in embs]
            if dump:
                dump.write(json.dumps({"f": tracker.f, "t": round(t, 3),
                                       "rej": [tr.tid for tr, r in zip(due, res["results"]) if not r["accept"]],
                                       "ok": [[tr.tid, b, round(sc, 4), round(s2, 4)] for (tr, _), (b, sc, s2) in zip(ok, matches)]}) + "\n")
            for (tr, r), (best, score, second) in zip(ok, matches):
                tr.add_obs(best, score, tracker.f, tracker.p, second)                # SG-4 identity evidence
                tr.quality = r["quality"]
            sg3_calls += len(ok)
            tracker.resolve_conflicts()
            c4 = time.perf_counter()
            obs = [Observation(t, tr.tid, tr.sid if tr.locked else UNKNOWN, tr.confidence(),
                               getattr(tr, "quality", 1.0)) for tr in visible]
            if t >= next_sg5 - 1e-6:   # SG-5's N/window were tuned at 2 observations per second
                decider.update(t, obs)                                               # SG-5
                # step the schedule, not "last = t": with frames every 0.2 s or 0.4 s that
                # gave 1.67 or 1.25 per second; this keeps the average at sg5_hz
                next_sg5 = max(next_sg5 + 1 / a.sg5_hz, t)
            c5 = time.perf_counter()
            for k, v in zip(ms, (c1 - c0, c2 - c1, c3 - c2, c4 - c3, c5 - c4, c5 - c0)):
                ms[k].append(v * 1000)
            log.write(json.dumps({"frame_id": fid, "timestamp": round(t, 3),
                                  "tracks": [{**o.__dict__, "not_enrolled": tr.not_enrolled,
                                              "box": [round(float(v), 1) for v in tr.box]}
                                             for o, tr in zip(obs, visible)]}) + "\n")
            ne_peak = max(ne_peak, sum(tr.not_enrolled for tr in visible))
            n += 1
            peak_rss = max(peak_rss, proc.memory_info().rss)
            fps = n / (time.perf_counter() - wall0)
            if t - last_save >= 30:
                write_attendance(out, decider.d, names, t, ne_peak)
                last_save = t
                print(f"t={t:7.1f}s  frames={n}  {fps:.1f} FPS  tracks={len(visible)}  "
                      f"present={sum(d.status == 'Present' for d in decider.d.values())}/{len(roster)}")
            if a.save_video or a.show:
                vis = draw(frame, visible, names, decider, t, fps)
                if a.save_video:
                    small = cv2.resize(vis, (1280, round(vis.shape[0] * 1280 / vis.shape[1])))
                    if writer is None:
                        rate = (frames.fps / a.every) if not live else max(1.0, fps)
                        writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 rate, small.shape[1::-1])
                    writer.write(small)
                if a.show:
                    cv2.imshow("RollCall.ai", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        log.close()
        if dump:
            dump.close()
        if writer is not None:
            writer.release()
        if live:
            frames.stop = True
        final = decider.finalize(t)
        write_attendance(out, final, names, t, ne_peak)
        wall = time.perf_counter() - wall0
        stat = lambda v: {"mean": round(float(np.mean(v[1:] or v)), 2), "p95": round(float(np.percentile(v[1:] or v, 95)), 2)} if v else None
        summary = {
            "source": "live stream" if live and "://" in str(a.source) else str(a.source),
            "start_s": a.start, "session_s": round(t - (t_start or 0), 1), "processed_frames": n,
            "every": a.every, "id_thr": a.id_thr, "frame_margin": a.frame_margin, "sg1_weights": Path(a.weights).name, "sg3_device": "gpu" if sface_gpu else "cpu", "imgsz": a.imgsz, "sg5_algo": a.algo,
            "fps_end_to_end": round(n / wall, 2) if wall else None,
            "ms_per_frame": {k: stat(v) for k, v in ms.items()},
            "sg2_calls": sg2_calls, "sg3_calls": sg3_calls, "detections": tracker.stats["detections"],
            "recognition_saved": round(1 - sg2_calls / max(1, tracker.stats["detections"]), 3),
            "tracks_confirmed": tracker.stats["confirmed_tracks"], "conflicts_resolved": tracker.stats["conflicts_resolved"],
            "stream_drops": frames.drops, "peak_rss_mb": round(peak_rss / 2 ** 20),
            "attendance": {s: sum(d.status == s for d in final.values()) for s in ("Present", "Uncertain", "Absent")},
            "enrolled": len(roster),
            "class_list_without_photo": sum(s not in final for s in names),
            "not_enrolled_faces_peak": ne_peak,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        if a.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
