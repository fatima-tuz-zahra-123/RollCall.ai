"""Verification sheet for a run: one row per enrolled student, enrollment face next to the lecture faces the system
locked to that student (spread over the lecture, largest face in each slice). A person checks each row by eye:
are the crops the same person? That is the ground truth for attendance precision, without labelling every frame.

    python industry/verify_sheet.py runs/full_v3_laptop module_sg3/gallery_class_v3 "path/to/lecture.mp4"

Writes verify_sheet_pN.jpg (10 students per page) + verify_sheet.json into the run folder. Contains faces: keep local.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg6_report import enrollment_faces  # noqa: E402

CELL, PER, ROWS = 120, 6, 10
COL = {"Present": (60, 160, 60), "Uncertain": (0, 150, 230), "Absent": (60, 60, 200)}


def pick(obs, k):
    """k samples spread over time: split the student's confident sightings into k slices, largest face in each."""
    if not obs:
        return []
    obs = sorted(obs, key=lambda o: o[0])
    out = []
    for chunk in np.array_split(np.arange(len(obs)), min(k, len(obs))):
        if len(chunk):
            out.append(max((obs[i] for i in chunk), key=lambda o: (o[2][2] - o[2][0]) * (o[2][3] - o[2][1])))
    return out


def crop(frame, box):
    x1, y1, x2, y2 = box
    s = max(x2 - x1, y2 - y1) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = frame.shape[:2]
    a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    img = frame[b:int(min(h, cy + s / 2)), a:int(min(w, cx + s / 2))]
    return cv2.resize(img, (CELL, CELL), interpolation=cv2.INTER_CUBIC) if img.size else np.zeros((CELL, CELL, 3), np.uint8)


def label(img, text, y, col=(255, 255, 255), scale=0.42):
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("gallery")
    ap.add_argument("video")
    a = ap.parse_args()
    run = Path(a.run)
    att = json.loads((run / "attendance.json").read_text())["students"]
    students = [s for s in att if s.get("status") in COL]
    seen = defaultdict(list)                     # sid -> (t, frame_id, box, track_id)
    for line in open(run / "tracks.jsonl"):
        rec = json.loads(line)
        for tr in rec["tracks"]:
            if tr["student_id"] != "UNKNOWN" and tr["confidence"] >= 0.8:
                seen[tr["student_id"]].append((rec["timestamp"], rec["frame_id"], tr["box"], tr["track_id"]))

    plan = {s["student_id"]: pick(seen.get(s["student_id"], []), PER) for s in students}
    need = sorted({o[1] for v in plan.values() for o in v})
    cap, frames = cv2.VideoCapture(a.video), {}
    for fid in need:                             # seek once per needed frame, in order
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, fr = cap.read()
        if ok:
            frames[fid] = fr
    enroll = enrollment_faces(a.gallery)

    order = {"Present": 0, "Uncertain": 1, "Absent": 2}
    students.sort(key=lambda s: (order[s["status"]], s["name"]))
    rows, index = [], []
    for n, s in enumerate(students, 1):
        sid = s["student_id"]
        row = np.full((CELL, CELL * (PER + 2), 3), 245, np.uint8)
        info = row[:, :CELL]
        info[:] = (40, 40, 40)
        label(info, f"#{n}", 18, (255, 255, 255), 0.55)
        for i, part in enumerate([s["name"][:14], s["status"], f"{len({o[3] for o in seen.get(sid, [])})} tracks",
                                  f"{len(seen.get(sid, []))} sightings"]):
            label(info, part, 40 + 20 * i, COL[s["status"]] if i == 1 else (230, 230, 230))
        if sid in enroll:
            face = cv2.imdecode(np.frombuffer(enroll[sid], np.uint8), cv2.IMREAD_COLOR)
            row[:, CELL:2 * CELL] = cv2.resize(face, (CELL, CELL))
            label(row[:, CELL:2 * CELL], "enrolled", CELL - 6, (255, 255, 0))
        for j, (t, fid, box, tid) in enumerate(plan[sid]):
            if fid in frames:
                c = crop(frames[fid], box)
                label(c, f"{chr(97 + j)}  {int(t // 60)}:{int(t % 60):02d}", CELL - 6)
                row[:, (j + 2) * CELL:(j + 3) * CELL] = c
        cv2.line(row, (2 * CELL - 1, 0), (2 * CELL - 1, CELL), (0, 0, 0), 2)
        rows.append(row)
        index.append({"row": n, "student_id": sid, "name": s["name"], "status": s["status"],
                      "crops": [{"id": chr(97 + j), "t": round(o[0], 1), "track": o[3]} for j, o in enumerate(plan[sid])]})

    for p in range(0, len(rows), ROWS):
        sheet = np.vstack([np.vstack([r, np.full((4, r.shape[1], 3), 255, np.uint8)]) for r in rows[p:p + ROWS]])
        cv2.imwrite(str(run / f"verify_sheet_p{p // ROWS + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (run / "verify_sheet.json").write_text(json.dumps(index, indent=1))
    print(f"{len(rows)} students, {(len(rows) + ROWS - 1) // ROWS} page(s) in {run}")


if __name__ == "__main__":
    main()
