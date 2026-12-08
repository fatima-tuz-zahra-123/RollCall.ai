"""SG-2 Face Quality, Alignment & Preprocessing (V1 interface: see interfaces/sg2_v1_interface.md).

    from sg2_quality import load_config, process_frame
    out = process_frame(frame_bgr, faces, load_config("config/baseline_v1.json"), frame_id=7)

Input  faces: [{"box": [x, y, w, h], "det_conf": 0.93, "landmarks": [[x, y] * 5] or None}, ...]
Output: {"frame_id": 7, "results": [{"face_index", "accept", "reason", "quality", "metrics", "face"}, ...]}
Never raises on bad input: a bad face becomes accept=False with a reason code.

Landmark fallback (V1.1): SG-1's YOLOv12n-face is a box-only detector (no keypoint head). If a face arrives with
landmarks = None and the config has "landmark_fallback", SG-2 finds the 5 landmarks itself by running YuNet on
the padded box ROI, then aligns as usual. metrics["lmk_source"] records where the landmarks came from.
"""
import json
from pathlib import Path

import cv2
import numpy as np

SG2_DIR = Path(__file__).resolve().parent

# ArcFace / InsightFace 5-point template for a 112x112 face (same one OpenCV Zoo + insightface use).
# Order = image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth corner.
TEMPLATE_112 = np.float32([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                           [41.5493, 92.3655], [70.7299, 92.2041]])
REASONS = ("bad_input", "low_det_conf", "too_small", "no_landmarks", "pose", "align_failed", "blurry", "illumination")


def load_config(path):
    return json.loads(Path(path).read_text())


def _crop_resize(frame, box, margin, size):
    """No-alignment path: square crop around the box (+margin), resized. Out-of-frame pixels are edge-replicated."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    s = size / side  # scale + translate only (no rotation) -> same warpAffine path as alignment
    M = np.float32([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]])
    return cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def align(frame, landmarks, size=112):
    """Similarity transform (rotation + uniform scale + shift) of 5 landmarks onto the template."""
    M, _ = cv2.estimateAffinePartial2D(np.float32(landmarks), TEMPLATE_112 * (size / 112), method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


_YUNET_CACHE = {}


def _yunet(model_path, min_score):
    path = Path(model_path)
    if not path.is_absolute():
        path = SG2_DIR / path
    key = (str(path), min_score)
    if key not in _YUNET_CACHE:
        if not path.is_file():  # configuration error, not bad input -> fail loudly with the fix
            raise FileNotFoundError(f"{path} missing: run `python module_sg2/scripts/download_assets.py --models`")
        _YUNET_CACHE[key] = cv2.FaceDetectorYN.create(str(path), "", (320, 320), min_score, 0.3, 50)
    return _YUNET_CACHE[key]


def roi_landmarks(frame, box, lf):
    """Box-only upstream detector -> find the 5 landmarks of THIS face with YuNet on a padded, resized ROI.

    The ROI is a square of side max(w, h) * (1 + 2*pad) around the box centre, resized to roi_size px, so a
    24 px back-row face and a 300 px front-row face both reach YuNet at ~100 px. Of YuNet's detections we keep
    the one whose centre is nearest the ROI centre, and only if it lies inside the original box (otherwise it
    is a neighbour's face caught in the padding). Returns (landmarks in full-frame pixels, yunet score) or
    (None, None).
    """
    x, y, w, h = box
    S = int(lf.get("roi_size", 160))
    side = max(w, h) * (1 + 2 * lf.get("pad", 0.3))
    s = S / side
    tx, ty = S / 2 - s * (x + w / 2), S / 2 - s * (y + h / 2)
    M = np.float32([[s, 0, tx], [0, s, ty]])
    roi = cv2.warpAffine(frame, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    det = _yunet(lf["model"], lf.get("min_score", 0.3))
    det.setInputSize((S, S))
    _, faces = det.detect(roi)
    if faces is None or len(faces) == 0:
        return None, None
    centres = faces[:, :2] + faces[:, 2:4] / 2
    i = int(np.argmin(np.linalg.norm(centres - S / 2, axis=1)))
    if np.abs(centres[i] - S / 2).max() > s * max(w, h) / 2:
        return None, None
    lmk_roi = faces[i, 4:14].reshape(5, 2)
    lmk = (lmk_roi - [tx, ty]) / s  # invert the scale+shift back to full-frame pixels
    return lmk.astype(float).tolist(), float(faces[i, 14])


def pitch_proxy(lmk):
    """Where the nose sits between the eye line and the mouth line, measured perpendicular to the eyes.
    ArcFace template = 0.49 (frontal). Head tilted down (seen from a high camera) pushes the nose towards
    the mouth line, so the value goes up; tilted back it goes down. Roll-invariant like yaw_proxy."""
    lmk = np.float32(lmk)
    e = lmk[1] - lmk[0]
    n = np.float32([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-6)   # unit normal to the eye line
    eye_mid, mouth_mid = (lmk[0] + lmk[1]) / 2, (lmk[3] + lmk[4]) / 2
    return float(np.dot(lmk[2] - eye_mid, n) / (np.dot(mouth_mid - eye_mid, n) + 1e-6))


def yaw_proxy(lmk):
    """Nose offset from the eye midpoint, measured ALONG the eye axis, / eye distance.
    ~0 frontal, grows as the head turns; sign = direction. Along-axis makes it roll-invariant
    (a tilted but frontal face must not look 'turned')."""
    lmk = np.float32(lmk)
    eye_vec = lmk[1] - lmk[0]
    eye_d = float(np.linalg.norm(eye_vec)) + 1e-6
    return float(np.dot(lmk[2] - (lmk[0] + lmk[1]) / 2, eye_vec / eye_d) / eye_d)


def image_metrics(face112):
    g = cv2.cvtColor(face112, cv2.COLOR_BGR2GRAY)
    return {"blur": float(cv2.Laplacian(g, cv2.CV_64F).var()),     # sharpness: variance of 2nd derivative
            "brightness": float(g.mean()),
            "sat_frac": float(((g < 10) | (g > 245)).mean())}       # share of crushed/blown pixels


def heuristic_quality(m, cfg):
    """Baseline soft score in [0,1]: mean of normalised sharpness, size, pose, exposure terms. Heuristic, not learned."""
    q = cfg["quality_ref"]
    terms = [min(1.0, m["blur"] / q["blur"]),
             min(1.0, m["face_px"] / q["face_px"]),
             max(0.0, 1 - abs(m["yaw"]) / q["yaw"]) if m["yaw"] is not None else 0.5,
             max(0.0, 1 - abs(m["brightness"] - 128) / 128) * (1 - m["sat_frac"])]
    return round(float(np.mean(terms)), 4)


def assess_face(frame, face, cfg):
    g = cfg["gates"]
    r = {"accept": False, "reason": None, "quality": 0.0, "metrics": {}, "face": None, "landmarks": None}
    try:
        box = [float(v) for v in face["box"]]
        assert len(box) == 4 and box[2] > 0 and box[3] > 0 and frame is not None and frame.ndim == 3
    except Exception:
        r["reason"] = "bad_input"
        return r
    lmk = face.get("landmarks")
    if lmk is not None and np.shape(lmk) != (5, 2):
        lmk = None
    m = r["metrics"]
    m["face_px"] = float(min(box[2], box[3]))
    m["det_conf"] = float(face.get("det_conf", 1.0))
    m["lmk_source"] = "sg1" if lmk is not None else None
    m["yaw"] = m["pitch"] = None

    def reject(reason):
        r["reason"] = reason
        return r

    # cheap gates first, so the landmark fallback never runs on faces we would drop anyway
    if g.get("min_det_conf") is not None and m["det_conf"] < g["min_det_conf"]:
        return reject("low_det_conf")
    if g.get("min_face_px") is not None and m["face_px"] < g["min_face_px"]:
        return reject("too_small")
    if lmk is None and cfg.get("landmark_fallback") and cfg["align"] == "similarity5":
        lmk, m["lmk_score"] = roi_landmarks(frame, box, cfg["landmark_fallback"])
        if lmk is not None:
            m["lmk_source"] = cfg["landmark_fallback"].get("method", "yunet_roi")
    if lmk is not None:
        m["yaw"], m["pitch"] = yaw_proxy(lmk), pitch_proxy(lmk)
    if cfg["align"] == "similarity5" and lmk is None:
        return reject("no_landmarks")
    if g.get("max_abs_yaw") is not None and m["yaw"] is not None and abs(m["yaw"]) > g["max_abs_yaw"]:
        return reject("pose")
    # head tilted down/up: on the CCTV this hurt recognition more than turning sideways (EXP-6)
    if g.get("max_pitch_dev") is not None and m["pitch"] is not None and abs(m["pitch"] - 0.495) > g["max_pitch_dev"]:
        return reject("pose")
    size = cfg["output_size"]
    out = align(frame, lmk, size) if cfg["align"] == "similarity5" else _crop_resize(frame, box, cfg["crop_margin"], size)
    if out is None:
        return reject("align_failed")
    m.update(image_metrics(out))
    # illumination BEFORE blur: a very dark face also has low Laplacian variance (no contrast), so checking
    # blur first would mislabel it "blurry" (seen in results/before_after.png, exposure=0.1)
    lo, hi = g.get("brightness_range") or (None, None)
    if lo is not None and not lo <= m["brightness"] <= hi:
        return reject("illumination")
    if g.get("max_sat_frac") is not None and m["sat_frac"] > g["max_sat_frac"]:
        return reject("illumination")
    if g.get("min_blur") is not None and m["blur"] < g["min_blur"]:
        return reject("blurry")
    r.update(accept=True, face=out, quality=heuristic_quality(m, cfg))
    r["landmarks"] = lmk  # full-frame 5 points actually used for alignment (useful for SG-4 / debugging)
    return r


def process_frame(frame, faces, cfg, frame_id=None, timestamp=None):
    """One result per input face, same order. Empty faces -> empty results.
    timestamp = seconds from video start (or None); it is only carried through to the SG-3/SG-4 handoff."""
    results = []
    for i, f in enumerate(faces or []):
        res = assess_face(frame, f, cfg)
        res["face_index"] = i
        results.append(res)
    return {"frame_id": frame_id, "timestamp": timestamp, "results": results}


def sg3_items(out, faces=None):
    """SG-2 -> SG-3 handoff: one dict per ACCEPTED face, ready for SFace (`recognizer.match(item["face"], None)`).

        face_id    "<frame_id>_<face_index>", unique within a run (NOT a person/track ID)
        track_id   always None: tracking is SG-4's job, SG-2 sees one frame at a time
        face       112x112x3 uint8 BGR numpy array, aligned to the ArcFace template, no normalisation
        quality    0-1 soft score; box = SG-1 box [x, y, w, h] in frame pixels (if `faces` is given)
        landmarks  the 5 points (x, y) in frame pixels used for alignment (SG-1's, else our YuNet fallback)
        timestamp  seconds from video start, or None
    """
    items = []
    for r in out["results"]:
        if not r["accept"]:
            continue
        i = r["face_index"]
        items.append({"frame_id": out["frame_id"], "timestamp": out.get("timestamp"), "face_index": i,
                      "face_id": f"{out['frame_id']}_{i}", "track_id": None,
                      "face": r["face"], "quality": r["quality"], "landmarks": r["landmarks"],
                      "box": [float(v) for v in faces[i]["box"]] if faces else None})
    return items


def save_sg3_npz(path, out, faces=None):
    """Write the SG-3 handoff for one frame as .npz (load with np.load(path, allow_pickle=False)).
    Keys: faces (N,112,112,3) uint8 BGR | face_ids (N,) str | face_index (N,) int | quality (N,) float |
    boxes (N,4) float [x,y,w,h] | landmarks (N,5,2) float | frame_id, timestamp scalars (-1 = unknown).
    N = 0 is valid (no accepted face in this frame)."""
    items = sg3_items(out, faces)
    size = items[0]["face"].shape[0] if items else 112
    ts = out.get("timestamp")
    np.savez_compressed(
        path,
        frame_id=np.array(-1 if out["frame_id"] is None else out["frame_id"]),
        timestamp=np.array(-1.0 if ts is None else float(ts)),
        landmarks=np.array([it["landmarks"] for it in items], dtype=np.float32).reshape(-1, 5, 2),
        faces=np.stack([it["face"] for it in items]) if items else np.zeros((0, size, size, 3), np.uint8),
        face_ids=np.array([it["face_id"] for it in items], dtype=str),
        face_index=np.array([it["face_index"] for it in items], dtype=np.int32),
        quality=np.array([it["quality"] for it in items], dtype=np.float32),
        boxes=np.array([it["box"] for it in items], dtype=np.float32).reshape(-1, 4) if faces else np.zeros((len(items), 4), np.float32))
    return len(items)


def to_json(out):
    """Same dict without the image arrays (for logging / handing metadata to SG-4/SG-5)."""
    return {"frame_id": out["frame_id"], "timestamp": out.get("timestamp"),
            "results": [{k: v for k, v in r.items() if k != "face"} for r in out["results"]]}


if __name__ == "__main__":  # self-check on synthetic data: python module_sg2/sg2_quality.py
    rng = np.random.default_rng(0)
    frame = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 1.2)
    th = np.deg2rad(20)
    R = np.float32([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lmk = ((TEMPLATE_112 - 56) @ R.T * 1.6 + [320, 240]).tolist()
    good = {"box": [230, 150, 180, 180], "det_conf": 0.9, "landmarks": lmk}
    cfg = load_config(Path(__file__).parent / "config" / "baseline_v1.json")
    r = assess_face(frame, good, cfg)
    assert r["accept"] and r["face"].shape == (112, 112, 3), r
    # alignment check: warping the landmarks with the fitted transform lands them on the template
    M, _ = cv2.estimateAffinePartial2D(np.float32(lmk), TEMPLATE_112, method=cv2.LMEDS)
    assert np.abs(np.float32(lmk) @ M[:, :2].T + M[:, 2] - TEMPLATE_112).max() < 1e-3
    assert assess_face(cv2.GaussianBlur(frame, (0, 0), 5), good, cfg)["reason"] == "blurry"
    assert assess_face(frame, {**good, "box": [0, 0, 20, 20]}, cfg)["reason"] == "too_small"
    assert assess_face(frame, {**good, "landmarks": None}, cfg)["reason"] == "no_landmarks"
    assert assess_face(frame, {**good, "det_conf": 0.1}, cfg)["reason"] == "low_det_conf"
    turned = [p[:] for p in lmk]
    turned[2] = [lmk[2][0] + 25, lmk[2][1]]
    assert assess_face(frame, {**good, "landmarks": turned}, cfg)["reason"] == "pose"
    assert assess_face((frame * 0.1).astype(np.uint8), good, cfg)["reason"] in ("illumination", "blurry")
    assert assess_face(None, good, cfg)["reason"] == "bad_input"
    assert assess_face(frame, {"box": "junk"}, cfg)["reason"] == "bad_input"
    assert process_frame(frame, [], cfg, 1) == {"frame_id": 1, "timestamp": None, "results": []}
    crop_cfg = {**cfg, "align": "crop"}
    assert assess_face(frame, {**good, "landmarks": None}, crop_cfg)["face"].shape == (112, 112, 3)
    print("sg2_quality self-check: 12/12 passed")
