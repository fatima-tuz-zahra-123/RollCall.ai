# Our port of SG-4's Kalman + two-stage Hungarian tracker with identity lock (same code as module_sg4/tracker.py).
"""SG-4 multi-face tracker for the integrated pipeline.

Ported from SG-4's Colab notebook (face_id_sg4.py, CELL 12: KF + two-stage IoU/Hungarian
association + identity evidence locking). What changed for integration:
  - detections come from SG-1 (V1 faces: box [x, y, w, h] + det_conf), not MTCNN
  - identity evidence comes from SG-3 results (best_match + score), not FaceNet embeddings
  - re-entry merging by embedding was dropped: SG-3 returns no embeddings, and SG-5
    aggregates per student_id, so a student who leaves and comes back is still one student

    tracker = FaceTracker()
    tracks = tracker.step(sg1_faces)          # -> confirmed, visible tracks this frame
    for t in tracker.due(tracks): ...           # tracks that should be sent through SG-2 + SG-3 now
    t.add_obs(sg3_result["best_match"], sg3_result["score"])   # after SG-3
    tracker.resolve_conflicts()
"""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

UNKNOWN = "UNKNOWN"

# SG-4's parameters, re-scaled from 25 fps / MTCNN to our processed-frame rate / YOLO confidences
P = dict(
    DET_HIGH=0.50, DET_LOW=0.25,         # two-stage association (SG-1 YOLO conf; SG-2 gate is 0.5)
    IOU_HIGH=0.30, IOU_LOW=0.20,
    MIN_HITS=3, MAX_AGE=15,              # confirm after 3 hits; keep a lost track 15 processed frames
    RECOG_UNLOCKED=1, RECOG_LOCKED=10,   # recognition interval in processed frames
    ID_THR=0.363, ID_MARGIN=0.05,        # SG-3's SFace threshold; top1 - top2 margin
    LOCK_MIN_OBS=3, UNLOCK_OBS=4,
    NOT_ENROLLED_OBS=5,
    FRAME_MARGIN=0.0,
    NO_RELOCK=False,                     # a track that lost a name conflict stays unnamed (no falling back to a look-alike)
    CLAIM_MARGIN=0.0,                    # two faces claim one student: the winner must lead by this much, else neither keeps it                    # per-frame clear-winner check (best - runner-up score in SG-3); 0 = off                  # usable SG-3 results with no lock -> show as "not enrolled"
)


def xywh_to_xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h], float)


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def associate(tboxes, dboxes, thr):
    """Hungarian on IoU -> (matches [(t, d)], unmatched tracks, unmatched detections)."""
    iou = iou_matrix(tboxes, dboxes)
    if iou.size == 0:
        return [], list(range(len(tboxes))), list(range(len(dboxes)))
    r, c = linear_sum_assignment(-iou)
    m = [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]
    mt, md = {i for i, _ in m}, {j for _, j in m}
    return m, [i for i in range(len(tboxes)) if i not in mt], [j for j in range(len(dboxes)) if j not in md]


class KF:
    """Constant-velocity Kalman filter, state [cx, cy, w, h, vcx, vcy, vw, vh] (SG-4's values)."""

    def __init__(self, box):
        x1, y1, x2, y2 = box
        self.x = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 0, 0, 0, 0], float)
        self.P = np.diag([10, 10, 10, 10, 100, 100, 100, 100]).astype(float)
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)
        self.Q = np.diag([1, 1, 1, 1, .5, .5, .5, .5])
        self.R = np.diag([4, 4, 8, 8]).astype(float)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2:4] = np.maximum(self.x[2:4], 1)
        return self.box()

    def update(self, box):
        x1, y1, x2, y2 = box
        z = np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(8) - K @ self.H) @ self.P

    def box(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Track:
    def __init__(self, tid, box, conf, det_index, f):
        self.tid = tid
        self.kf = KF(box)
        self.box, self.conf, self.det_index = np.asarray(box, float), float(conf), det_index
        self.hits, self.miss, self.confirmed = 1, 0, False
        self.first = self.last = f
        self.last_recog = -10 ** 9
        self.votes = defaultdict(float)   # SG-3 best_match -> summed score
        self.agree = defaultdict(int)     # SG-3 best_match -> times it was the best match
        self.margin = defaultdict(float)  # SG-3 best_match -> summed (best - runner-up) score
        self.n_obs, self.contra, self.banned = 0, 0, set()
        self.sid, self.score, self.locked = UNKNOWN, 0.0, False

    def needs_recog(self, f, p=P):
        return f - self.last_recog >= (p["RECOG_LOCKED"] if self.locked else p["RECOG_UNLOCKED"])

    @property
    def not_enrolled(self):
        """Enough usable faces and still matches no enrolled student: someone outside the class list.
        Display only; it flips to the name if later evidence locks an identity."""
        return not self.locked and self.n_obs >= P["NOT_ENROLLED_OBS"]

    def confidence(self):
        """Identity confidence for SG-5 (0-1): share of SG-3 calls on this track that named the locked student."""
        return self.agree[self.sid] / self.n_obs if self.locked and self.n_obs else 0.0

    def add_obs(self, best_match, score, f, p=P, second=None):
        """One SG-3 result for this track. best_match None = SG-2 rejected the face (no evidence).
        second = SG-3's runner-up score for this face. A face that is not enrolled usually lands on its closest
        look-alike, so its best and runner-up are close; a lock needs the name to be a clear winner on average."""
        self.last_recog = f
        if best_match is None or score is None:
            return
        self.n_obs += 1
        self.votes[best_match] += score
        self.agree[best_match] += 1
        if second is not None:
            self.margin[best_match] += score - second
        mean = {k: v / self.n_obs for k, v in self.votes.items() if k not in self.banned}
        ranked = sorted(mean.items(), key=lambda kv: -kv[1]) or [(UNKNOWN, 0.0)]
        top_id, top = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        if not self.locked:
            self.score = top
            clear = self.margin[top_id] / max(1, self.agree[top_id]) >= p["FRAME_MARGIN"]
            fresh = not (p["NO_RELOCK"] and self.banned)
            if self.n_obs >= p["LOCK_MIN_OBS"] and top >= p["ID_THR"] and top - second >= p["ID_MARGIN"] and clear and fresh:
                self.sid, self.locked = top_id, True
        else:
            self.score = mean.get(self.sid, 0.0)
            contra = best_match != self.sid and score >= p["ID_THR"]
            self.contra = self.contra + 1 if contra else 0
            if self.contra >= p["UNLOCK_OBS"]:   # the tracker probably swapped faces: restart evidence
                self.sid, self.locked, self.contra = UNKNOWN, False, 0
                self.votes, self.agree, self.margin = defaultdict(float), defaultdict(int), defaultdict(float)
                self.votes[best_match], self.agree[best_match], self.n_obs = score, 1, 1


class FaceTracker:
    def __init__(self, p=None):
        self.p = dict(P, **(p or {}))
        self.tracks, self.f, self.next_id = [], 0, 1
        self.stats = defaultdict(int)

    def step(self, faces):
        """faces: SG-1 V1 list [{box: [x, y, w, h], det_conf}]. Returns confirmed tracks seen this frame;
        each has .det_index = index of its detection in `faces` (so SG-2 can be called on that face)."""
        p = self.p
        self.f += 1
        boxes = np.array([xywh_to_xyxy(d["box"]) for d in faces], float).reshape(-1, 4)
        probs = np.array([d.get("det_conf", 1.0) for d in faces], float)
        keep = np.where(probs >= p["DET_LOW"])[0]
        self.stats["detections"] += len(keep)
        for t in self.tracks:
            t.box = t.kf.predict()
            t.det_index = None
        hi = keep[probs[keep] >= p["DET_HIGH"]]
        lo = keep[probs[keep] < p["DET_HIGH"]]
        # stage 1: all tracks <-> confident detections; stage 2: leftover confirmed tracks <-> weak ones
        m1, ut, ud_hi = associate([t.box for t in self.tracks], boxes[hi], p["IOU_HIGH"])
        matched = [(self.tracks[i], hi[j]) for i, j in m1]
        rem = [self.tracks[i] for i in ut if self.tracks[i].confirmed]
        m2, _, _ = associate([t.box for t in rem], boxes[lo], p["IOU_LOW"])
        matched += [(rem[i], lo[j]) for i, j in m2]
        mset = {id(t) for t, _ in matched}
        for t, d in matched:
            t.kf.update(boxes[d])
            t.box, t.conf, t.det_index = boxes[d], float(probs[d]), int(d)
            t.hits, t.miss, t.last = t.hits + 1, 0, self.f
            if not t.confirmed and t.hits >= p["MIN_HITS"]:
                t.confirmed = True
                self.stats["confirmed_tracks"] += 1
        alive = []
        for t in self.tracks:
            if id(t) in mset:
                alive.append(t)
                continue
            t.miss += 1
            if t.confirmed and t.miss <= p["MAX_AGE"]:
                alive.append(t)                     # tentative tracks die on their first miss
        for j in ud_hi:
            alive.append(Track(self.next_id, boxes[hi[j]], probs[hi[j]], int(hi[j]), self.f))
            self.next_id += 1
        self.tracks = alive
        return [t for t in self.tracks if t.confirmed and t.miss == 0]

    def due(self, visible):
        """Visible confirmed tracks that should be recognised this frame (SG-4's selective recognition)."""
        return [t for t in visible if t.needs_recog(self.f, self.p)]

    def resolve_conflicts(self):
        """Two locked tracks with the same student: the weaker one unlocks and may not take that ID again."""
        by_sid = defaultdict(list)
        for t in self.tracks:
            if t.locked:
                by_sid[t.sid].append(t)
        for sid, ts in by_sid.items():
            ts.sort(key=lambda t: (t.score, t.n_obs), reverse=True)
            if len(ts) > 1 and ts[0].score - ts[1].score < self.p["CLAIM_MARGIN"]:
                ts = [None] + ts                   # too close to call: nobody keeps the name
            for t in ts[1:]:
                t.banned.add(sid)
                t.sid, t.locked, t.contra = UNKNOWN, False, 0
                self.stats["conflicts_resolved"] += 1


if __name__ == "__main__":  # self-check: python module_sg4/tracker.py
    trk = FaceTracker()
    face = lambda x: {"box": [x, 100, 40, 50], "det_conf": 0.9}
    for k in range(4):                                   # one face drifting right, then a second appears
        vis = trk.step([face(100 + 3 * k)] + ([face(400)] if k >= 1 else []))
    assert [t.tid for t in vis] == [1, 2] and vis[0].det_index == 0, [(t.tid, t.det_index) for t in vis]
    t1 = vis[0]
    for s in (0.50, 0.55, 0.52):
        t1.add_obs("S_a", s, trk.f)
    assert t1.locked and t1.sid == "S_a" and t1.confidence() == 1.0 and not t1.not_enrolled
    stranger = Track(99, [0, 0, 40, 50], 0.9, 0, trk.f)
    for s in (0.20, 0.25, 0.22, 0.18):                   # best matches below SG-3's threshold
        stranger.add_obs("S_a", s, trk.f)
    assert not stranger.not_enrolled                     # 4 results: still checking
    stranger.add_obs("S_b", 0.21, trk.f)
    assert stranger.not_enrolled and not stranger.locked
    t2 = vis[1]
    for s in (0.60, 0.61, 0.62):
        t2.add_obs("S_a", s, trk.f)
    trk.resolve_conflicts()
    assert t2.locked and not t1.locked and "S_a" in t1.banned   # the stronger track keeps S_a
    assert trk.step([]) == [] and len(trk.tracks) == 2           # missed once: kept, not visible
    for _ in range(P["MAX_AGE"]):
        trk.step([])
    assert trk.tracks == []                                      # dropped after MAX_AGE misses
    weak = FaceTracker()
    assert weak.step([{"box": [0, 0, 30, 30], "det_conf": 0.3}]) == [] and weak.tracks == []  # weak dets never start tracks
    print("SG-4 tracker self-check: OK")
