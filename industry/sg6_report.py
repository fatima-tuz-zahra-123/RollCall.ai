"""End-of-class attendance report: one self-contained HTML file (images embedded; opens on any phone, prints to PDF).

Per student: enrollment photo next to the face the camera captured, decision (Present / Uncertain / Absent),
how long they were seen and when (timeline bar), first and last seen, when the decision was made.
Staff the system recognised are listed separately. Contains biometric data: share with the instructor only.

    python industry/sg6_report.py runs/industry --title "CS-477 Computer Vision" --room "CR #29" --clock 11:55
"""
import argparse
import base64
import html
import json
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[1]
STATUS = {"Present": ("#1e8e3e", "#e6f4ea"), "Uncertain": ("#b06000", "#fef7e0"), "Absent": ("#c5221f", "#fce8e6")}


def b64(jpg_bytes):
    return "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode()


def enrollment_faces(gallery):
    """student id -> 160 px face crop (JPEG bytes) from the most frontal enrollment photo SG-3 used for that student
    (smallest |yaw| from YuNet's eye and nose points), so a person checking the report sees a face they can compare."""
    prov = json.loads((Path(gallery) / "provenance.private.json").read_text())
    det = cv2.FaceDetectorYN.create(str(REPO / "module_sg2/models/face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6)
    best = {}                                   # sid -> (|yaw|, crop)
    for row in prov["template_rows"]:
        sid = row["student_id"]
        hits = list((REPO / "module_sg3/private_data").glob("*/" + row["image_path"]))
        img = cv2.imread(str(hits[0])) if hits else None
        if img is None:
            continue
        f = 640 / max(img.shape[:2])
        small = cv2.resize(img, None, fx=f, fy=f)
        det.setInputSize(small.shape[1::-1])
        _, faces = det.detect(small)
        yaw = 9.0
        if faces is not None:
            d = faces[faces[:, 2].argmax()]
            x, y, w, h = (d[:4] / f).astype(int)
            eye_l, eye_r, nose = d[4:6], d[6:8], d[8:10]
            yaw = abs(nose[0] - (eye_l[0] + eye_r[0]) / 2) / max(1e-6, abs(eye_r[0] - eye_l[0]))
            s = int(max(w, h) * 1.4)
            cx, cy = x + w // 2, y + h // 2
            img = img[max(0, cy - s // 2):cy + s // 2, max(0, cx - s // 2):cx + s // 2]
        if sid not in best or yaw < best[sid][0]:
            best[sid] = (yaw, img)
    return {sid: cv2.imencode(".jpg", cv2.resize(img, (160, 160)), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            for sid, (_, img) in best.items()}


def clock(sec, start_clock):
    """seconds since the session started -> 'mm:ss' or wall-clock 'HH:MM' if --clock was given."""
    if sec is None:
        return "-"
    if start_clock:
        h, m = map(int, start_clock.split(":"))
        total = h * 60 + m + int(sec // 60)
        return f"{total // 60 % 24:02d}:{total % 60:02d}"
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def dur(minutes):
    m, sec = divmod(round(minutes * 60), 60)
    return f"{m} min {sec:02d} s" if minutes < 10 else f"{minutes:.0f} min"


def timeline_svg(bins, n_bins, decided_bin, colour):
    w, h = 300, 18
    bw = w / max(1, n_bins)
    rects = "".join(f'<rect x="{b * bw:.1f}" y="2" width="{max(bw, 1.5):.1f}" height="{h - 4}" fill="{colour}"/>' for b in bins)
    mark = (f'<line x1="{decided_bin * bw:.1f}" y1="0" x2="{decided_bin * bw:.1f}" y2="{h}" stroke="#202124" '
            f'stroke-width="2"><title>decision</title></line>') if decided_bin is not None else ""
    return f'<svg width="{w}" height="{h}"><rect width="{w}" height="{h}" rx="3" fill="#f1f3f4"/>{rects}{mark}</svg>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gallery", default=str(REPO / "module_sg3/gallery_class"))
    ap.add_argument("--staff", default=str(REPO / "module_sg3/gallery_staff"))
    ap.add_argument("--title", default="Class attendance")
    ap.add_argument("--room", default="")
    ap.add_argument("--date", default="")
    ap.add_argument("--clock", default="", help="wall-clock time the session started, HH:MM (else times are mm:ss)")
    a = ap.parse_args()
    run = Path(a.run)
    att = json.loads((run / "attendance.json").read_text())["students"]
    tl = json.loads((run / "timeline.json").read_text())
    start, end, bin_s = tl["start"] or 0.0, tl["end"] or 0.0, tl["bin_s"]
    n_bins = int((end - start) // bin_s) + 1
    minutes = (end - start) / 60
    enrolled = enrollment_faces(a.gallery)
    rel = lambda v: None if v is None else v - start

    order = {"Present": 0, "Uncertain": 1, "Absent": 2}
    rows, counts = [], {k: 0 for k in order}
    for s in sorted(att, key=lambda r: (order.get(r["status"], 3), r["name"])):
        st = s["status"]
        if st not in order:                                   # e.g. "Not enrolled (no usable photo)"
            continue
        counts[st] += 1
        sid, fg, bg = s["student_id"], *STATUS[st]
        bins = tl["seen"].get(sid, [])
        seen_min = len(bins) * bin_s / 60
        ev = tl["evidence"].get(sid)
        cap = (f'<img src="{b64((run / "evidence" / ev["file"]).read_bytes())}" title="captured at '
               f'{clock(ev["t"] - start, a.clock)}, match {ev["score"]:.2f}">') if ev else '<div class="none">not seen</div>'
        enr = f'<img src="{b64(enrolled[sid])}">' if sid in enrolled else '<div class="none">-</div>'
        decided = rel(s.get("decision_time"))
        rows.append(f'''<tr>
<td class="ph">{enr}<div class="cap">enrolled</div></td><td class="ph">{cap}<div class="cap">captured</div></td>
<td><div class="nm">{html.escape(s["name"].replace("_", " "))}</div>
<span class="badge" style="color:{fg};background:{bg}">{st}</span></td>
<td>{timeline_svg(bins, n_bins, None if decided is None else int(decided // bin_s), fg)}
<div class="sub">seen {dur(seen_min)} of {dur(minutes)} ({100 * seen_min / max(minutes, 1e-9):.0f}%)</div></td>
<td class="t">{clock(rel(s.get("first_seen")), a.clock)}<br><span class="sub">first seen</span></td>
<td class="t">{clock(rel(s.get("last_seen")), a.clock)}<br><span class="sub">last seen</span></td>
<td class="t">{clock(decided, a.clock)}<br><span class="sub">marked</span></td></tr>''')

    staff_names = {}
    lookup = Path(a.staff) / "student_lookup.private.json"
    if lookup.exists():
        staff_names = {"staff:" + k: v.get("source_label", k) for k, v in json.loads(lookup.read_text()).items()}
    staff = [f'''<div class="st"><img src="{b64((run / "evidence" / e["file"]).read_bytes())}"><div>
<b>{html.escape(staff_names.get(sid, sid))}</b><div class="sub">seen {dur(len(tl["seen"].get(sid, [])) * bin_s / 60)}</div></div></div>'''
             for sid, e in tl["evidence"].items() if sid.startswith("staff:")]
    total = sum(counts.values())
    page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(a.title)} attendance</title><style>
body{{font-family:Segoe UI,Roboto,Arial,sans-serif;margin:24px;color:#202124}} h1{{margin:0;font-size:22px}}
.meta{{color:#5f6368;margin:4px 0 16px}} .kpi{{display:flex;gap:12px;margin-bottom:18px;flex-wrap:wrap}}
.k{{border-radius:10px;padding:10px 16px;min-width:110px}} .k b{{display:block;font-size:26px}}
table{{border-collapse:collapse;width:100%}} td{{padding:8px 10px;border-bottom:1px solid #e8eaed;vertical-align:middle}}
.ph img,.none{{width:72px;height:72px;border-radius:8px;object-fit:cover;display:block}}
.none{{background:#f1f3f4;color:#9aa0a6;font-size:11px;display:flex;align-items:center;justify-content:center}}
.cap{{font-size:10px;color:#9aa0a6;text-align:center}} .nm{{font-weight:600;margin-bottom:4px}}
.badge{{border-radius:12px;padding:2px 10px;font-size:12px;font-weight:600}} .sub{{font-size:11px;color:#5f6368}}
.t{{text-align:center;white-space:nowrap}} .st{{display:inline-flex;gap:8px;align-items:center;margin:6px 18px 6px 0}}
.st img{{width:56px;height:56px;border-radius:8px}} .foot{{color:#5f6368;font-size:11px;margin-top:18px;line-height:1.5}}
@media print{{body{{margin:8mm}} tr{{break-inside:avoid}}}}
</style></head><body>
<h1>{html.escape(a.title)}</h1>
<div class="meta">{html.escape(" · ".join(x for x in (a.room, a.date, f"session {dur(minutes)}") if x))}</div>
<div class="kpi">
<div class="k" style="background:#e6f4ea"><b style="color:#1e8e3e">{counts["Present"]}</b>Present</div>
<div class="k" style="background:#fef7e0"><b style="color:#b06000">{counts["Uncertain"]}</b>Uncertain (please review)</div>
<div class="k" style="background:#fce8e6"><b style="color:#c5221f">{counts["Absent"]}</b>Absent</div>
<div class="k" style="background:#f1f3f4"><b>{total}</b>Enrolled</div></div>
<table>{"".join(rows)}</table>
{"<h3>Staff recognised</h3>" + "".join(staff) if staff else ""}
<div class="foot">Present = at least 20 confident sightings within 60 seconds. "Seen" counts the 10-second slots in which the
student's identity was locked on a tracked face; the bar shows when, and the black line when the decision was made.
"Captured" is the highest-confidence face of that student in this session (hover for time and match score).
Uncertain students had some evidence but not enough: the instructor confirms them. Generated by RollCall.ai on the
Jetson; no video is stored. This page contains biometric data: share it only with the instructor.</div>
</body></html>'''
    out = run / "report.html"
    out.write_text(page, encoding="utf-8")
    print("report:", out, f"({counts})")


if __name__ == "__main__":
    main()
