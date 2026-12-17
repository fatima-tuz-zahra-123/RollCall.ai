"""Replay SG-4's identity lock and SG-5's decision from a logged run, with other settings, in seconds.

The run must come from `rollcall.py --dump-sg3` (every confirmed track recognised on every frame, each SG-3 result
logged with its runner-up score). Tracking itself does not depend on the lock settings, so the same tracks are
replayed; the lock schedule (every frame until locked, then every RECOG_LOCKED frames) is applied here.

    python integration/replay_identity.py runs/dump_3min --id-thr 0.363 0.40 --frame-margin 0 0.05 0.08 0.10
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from module_sg4.tracker import P, Track, UNKNOWN  # noqa: E402
from module_sg5.algo_a import NofM  # noqa: E402
from module_sg5.interface import Observation  # noqa: E402


def load(run):
    calls = {}
    for line in open(run / "sg3_calls.jsonl"):
        r = json.loads(line)
        calls[r["f"]] = r
    visible = [[tr["track_id"] for tr in json.loads(line)["tracks"]] for line in open(run / "tracks.jsonl")]
    times = [json.loads(line)["timestamp"] for line in open(run / "tracks.jsonl")]
    return calls, visible, times


def replay(calls, visible, times, roster, **over):
    p = dict(P, **over)
    tracks = {}
    locks = defaultdict(set)                         # student -> track ids that ever locked to them
    dec = NofM(roster, T=0.8, N=20, window=60.0)
    next_sg5 = -1e9
    for i, (vis, t) in enumerate(zip(visible, times)):
        f = i + 1
        c = calls.get(f, {"rej": [], "ok": []})
        for tid in c["rej"]:
            tr = tracks.setdefault(tid, Track(tid, [0, 0, 1, 1], 1.0, None, f))
            if tr.needs_recog(f, p):
                tr.add_obs(None, None, f, p)
        for tid, best, score, second in c["ok"]:
            tr = tracks.setdefault(tid, Track(tid, [0, 0, 1, 1], 1.0, None, f))
            if tr.needs_recog(f, p):
                tr.add_obs(best, score, f, p, second)
        by_sid = defaultdict(list)                   # SG-4's conflict rule
        for tid in vis:
            tr = tracks.get(tid)
            if tr is not None and tr.locked:
                by_sid[tr.sid].append(tr)
        for sid, ts in by_sid.items():
            ts.sort(key=lambda x: (x.score, x.n_obs), reverse=True)
            if len(ts) > 1 and ts[0].score - ts[1].score < p["CLAIM_MARGIN"]:
                ts = [None] + ts
            for x in ts[1:]:
                x.banned.add(sid)
                x.sid, x.locked, x.contra = UNKNOWN, False, 0
        for tid in vis:
            tr = tracks.get(tid)
            if tr is not None and tr.locked:
                locks[tr.sid].add(tid)
        if t >= next_sg5 - 1e-6:
            obs = [Observation(t, tid, tracks[tid].sid if tid in tracks and tracks[tid].locked else UNKNOWN,
                               tracks[tid].confidence() if tid in tracks else 0.0) for tid in vis]
            dec.update(t, obs)
            next_sg5 = max(next_sg5 + 0.5, t)
    final = dec.finalize(times[-1] if times else 0)
    return {s: d.status for s, d in final.items()}, {s: sorted(v) for s, v in locks.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gallery", default=str(REPO / "module_sg3" / "gallery_class_v3"))
    ap.add_argument("--id-thr", type=float, nargs="+", default=[0.363])
    ap.add_argument("--frame-margin", type=float, nargs="+", default=[0.0])
    ap.add_argument("--no-relock", type=int, nargs="+", default=[0])
    ap.add_argument("--claim-margin", type=float, nargs="+", default=[0.0])
    ap.add_argument("--out")
    a = ap.parse_args()
    run = Path(a.run)
    lookup = json.loads((Path(a.gallery) / "student_lookup.private.json").read_text())
    names = {k: v.get("source_label", k) for k, v in lookup.items()}
    roster = sorted(names)
    calls, visible, times = load(run)
    results = []
    for thr, fm, nr, cm in itertools.product(a.id_thr, a.frame_margin, a.no_relock, a.claim_margin):
        status, locks = replay(calls, visible, times, roster, ID_THR=thr, FRAME_MARGIN=fm, NO_RELOCK=bool(nr), CLAIM_MARGIN=cm)
        present = sorted(names[s] for s, v in status.items() if v == "Present")
        unc = sorted(names[s] for s, v in status.items() if v == "Uncertain")
        results.append({"id_thr": thr, "frame_margin": fm, "no_relock": nr, "claim_margin": cm, "present": present, "uncertain": unc,
                        "locks": {names[s]: v for s, v in locks.items()}})
        print(f"thr {thr:.3f} fm {fm:.2f} norelock {nr} claim {cm:.2f}: {len(present):2d} present, {len(unc)} uncertain | " + ", ".join(present))
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
