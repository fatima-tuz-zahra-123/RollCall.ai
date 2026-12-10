"""SG-5 attendance decision: N-of-M (same rule and settings as SG-5's chosen algorithm A).

Present  = at least N confident sightings (identity confidence >= T) inside some W-second window; once Present,
           stays Present. Fed at a fixed RATE (sightings per second) because N and W were tuned at 2 per second:
           the schedule steps by 1/RATE, so frames every 0.2 s or 0.4 s still give exactly 2 per second.
Uncertain = never reached N, but reached at least N/2 in its best window.  Absent = otherwise.

    python industry/sg5_decide.py     # self-check
"""
from collections import deque

T, N, W, RATE = 0.8, 20, 60.0, 2.0


class Attendance:
    def __init__(self, roster):
        self.hits = {s: deque() for s in roster}
        self.best = dict.fromkeys(roster, 0)
        self.d = {s: {"status": "Absent", "first_seen": None, "last_seen": None, "decision_time": None,
                      "confident_s": 0.0} for s in roster}
        self.next_t, self.prev_t = None, None

    def update(self, t, sightings):
        """sightings: [(student_id, confidence)] for every visible track this frame (unknown tracks may be left out).
        Returns False if this frame was skipped by the 2-per-second schedule."""
        if self.next_t is not None and t < self.next_t - 1e-6:
            return False
        self.next_t = t + 1 / RATE if self.next_t is None else max(self.next_t + 1 / RATE, t)
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t = t
        seen = set()
        for sid, conf in sightings:
            if sid in self.d and conf >= T:
                d = self.d[sid]
                d["first_seen"] = t if d["first_seen"] is None else d["first_seen"]
                d["last_seen"] = t
                self.hits[sid].append(t)
                seen.add(sid)
        for sid in seen:
            self.d[sid]["confident_s"] += dt
        for sid, q in self.hits.items():
            while q and t - q[0] > W:
                q.popleft()
            self.best[sid] = max(self.best[sid], len(q))
            if self.d[sid]["status"] != "Present" and len(q) >= N:
                self.d[sid].update(status="Present", decision_time=t)
        return True

    def final(self):
        for sid, d in self.d.items():
            if d["status"] != "Present" and self.best[sid] >= max(1, N // 2):
                d["status"] = "Uncertain"
        return self.d


if __name__ == "__main__":
    a = Attendance(["S1", "S2", "S3"])
    t = 0.0
    while t < 30:                                   # S1 seen confidently all the time, S2 weakly, S3 half the time
        a.update(t, [("S1", 0.9), ("S2", 0.5)] + ([("S3", 0.9)] if t < 6.5 else []))
        t = round(t + 0.2, 3)
    d = a.final()
    assert d["S1"]["status"] == "Present" and 9.4 <= d["S1"]["decision_time"] <= 9.6, d["S1"]
    assert d["S2"]["status"] == "Absent" and d["S3"]["status"] == "Uncertain"
    assert 59 <= len(a.hits["S1"]) <= 61, len(a.hits["S1"])                              # 2 per second over 30 s
    print("sg5_decide self-check: OK (Present after 20 sightings at 2 per second, about 9.5 s)")
