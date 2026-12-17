"""How well does a gallery separate the enrolled people? Uses only the enrollment templates (no video).

1. Closed set, leave one photo out: each template is a probe against all the others -> rank-1 accuracy.
2. Genuine vs impostor scores: genuine = best cosine to the person's own other templates,
   impostor = best cosine to each other person. EER and the threshold for 1% / 0.1% false matches.
3. Stranger test, leave one PERSON out: remove a person from the gallery, then show their photos.
   Any score >= threshold would give a stranger an enrolled name (the open-set mistake we saw in class).

Photos from one capture session look more alike than a CCTV face looks like its photo, so genuine scores here are
optimistic; the impostor side (who looks like whom) carries over to the classroom.

    python industry/eval_gallery.py module_sg3/gallery_class_v3 [--out runs/gallery_eval_v3.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLD = 0.363


def load(gallery):
    g = Path(gallery)
    with np.load(g / "sface_gallery.npz") as z:
        ids = sorted(z.files)
        emb = [z[s].astype(np.float32) for s in ids]
    lookup = json.loads((g / "student_lookup.private.json").read_text())
    names = [lookup.get(s, {}).get("source_label", s) for s in ids]
    return ids, names, emb


def rate_at(scores, thr):
    return float(np.mean(np.asarray(scores) >= thr)) if len(scores) else float("nan")


def thr_for_far(imp, far):
    imp = np.sort(np.asarray(imp))[::-1]
    k = max(int(np.floor(far * len(imp))), 1)
    return float(imp[k - 1]) + 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gallery")
    ap.add_argument("--out")
    a = ap.parse_args()
    ids, names, emb = load(a.gallery)
    T = np.concatenate(emb)
    owner = np.concatenate([[i] * len(e) for i, e in enumerate(emb)])
    S = T @ T.T
    n_id = len(ids)

    rank1, genuine, impostor, stranger_best, pairs = [], [], [], [], {}
    for t in range(len(T)):
        p = owner[t]
        per = np.full(n_id, -1.0)
        for j in range(n_id):
            m = (owner == j) & (np.arange(len(T)) != t)
            if m.any():
                per[j] = S[t, m].max()
        others = np.delete(per, p)
        stranger_best.append(others.max())                     # p removed from the gallery: best wrong name
        jbest = np.delete(np.arange(n_id), p)[np.argmax(others)]
        pairs.setdefault((min(p, jbest), max(p, jbest)), []).append(float(others.max()))
        impostor.extend(others.tolist())
        if (owner == p).sum() > 1:                              # needs another photo of the same person
            genuine.append(per[p])
            rank1.append(int(np.argmax(per) == p))

    genuine, impostor, stranger_best = map(np.asarray, (genuine, impostor, stranger_best))
    grid = np.linspace(0, 1, 2001)
    far = np.array([rate_at(impostor, x) for x in grid])
    frr = np.array([1 - rate_at(genuine, x) for x in grid])
    k = int(np.argmin(np.abs(far - frr)))
    t1, t01 = thr_for_far(impostor, 0.01), thr_for_far(impostor, 0.001)

    res = {
        "gallery": Path(a.gallery).name, "people": n_id, "templates": int(len(T)),
        "templates_per_person": {"min": int(min(map(len, emb))), "median": float(np.median(list(map(len, emb)))),
                                 "max": int(max(map(len, emb)))},
        "closed_set_rank1": {"probes": len(rank1), "correct": int(sum(rank1)), "accuracy": float(np.mean(rank1))},
        "genuine": {"n": int(len(genuine)), "mean": float(genuine.mean()), "p5": float(np.percentile(genuine, 5))},
        "impostor": {"n": int(len(impostor)), "mean": float(impostor.mean()), "p99": float(np.percentile(impostor, 99)),
                     "max": float(impostor.max())},
        "eer": {"value": float((far[k] + frr[k]) / 2), "threshold": float(grid[k])},
        "at_threshold_0.363": {"false_match_rate": rate_at(impostor, THRESHOLD),
                               "true_match_rate": rate_at(genuine, THRESHOLD),
                               "stranger_gets_a_name": rate_at(stranger_best, THRESHOLD)},
        "threshold_far_1pct": {"threshold": t1, "true_match_rate": rate_at(genuine, t1),
                               "stranger_gets_a_name": rate_at(stranger_best, t1)},
        "threshold_far_0.1pct": {"threshold": t01, "true_match_rate": rate_at(genuine, t01),
                                 "stranger_gets_a_name": rate_at(stranger_best, t01)},
        "people_who_look_alike (private)": sorted(
            [{"pair": [names[i], names[j]], "best": round(max(v), 3)} for (i, j), v in pairs.items()],
            key=lambda d: -d["best"])[:10],
    }
    print(json.dumps({k: v for k, v in res.items() if "private" not in k}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
