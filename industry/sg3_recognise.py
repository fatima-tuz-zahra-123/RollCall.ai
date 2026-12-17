"""SG-3 recognition on the GPU: SFace (OpenCV Zoo, 2021dec) on the aligned faces SG-2 left on the GPU, one FP16
batch per frame, matched against the class gallery with one matrix multiply.

score(face, student) = max cosine over that student's templates; best_match = the student with the highest score.
Whether that is a real identification is decided later (SG-4 needs 3 agreeing results above THRESHOLD).

    python industry/sg3_recognise.py     # self-check against OpenCV's SFace + SG-3's matcher
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "module_sg3" / "models" / "face_recognition_sface_2021dec.onnx"
GALLERY = REPO / "module_sg3" / "gallery_class"
STAFF = REPO / "module_sg3" / "gallery_staff"      # faculty + lab engineers: named on screen, never in attendance
THRESHOLD = 0.363                         # OpenCV Zoo's SFace cosine threshold (SG-3's choice)


class Recogniser:
    def __init__(self, gallery_dir=GALLERY, staff_dir=STAFF, staff_keep=None, device=None):
        """staff_keep: set of staff ids to load (the class's instructor and lab engineers); None = all.
        Every extra identity is one more wrong answer a student's face can land on, so load only who is expected."""
        import onnx
        from onnx2torch import convert
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.dev.type == "cuda"
        net = convert(onnx.load(str(MODEL))).eval().to(self.dev)
        self.net = net.half() if self.half else net
        ids, emb = [], []
        for folder, prefix in ((Path(gallery_dir), ""), (Path(staff_dir) if staff_dir else None, "staff:")):
            if folder is None or not (folder / "sface_gallery.npz").exists():
                continue
            with np.load(folder / "sface_gallery.npz") as g:
                for s in sorted(g.files):
                    if prefix and staff_keep is not None and s not in staff_keep:
                        continue
                    ids.append(prefix + s)
                    emb.append(g[s].astype(np.float32))
        for e in emb:
            assert e.ndim == 2 and e.shape[1] == 128 and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
        self.ids = ids                                                                 # students + "staff:..." ids
        self.students = [i for i in ids if not i.startswith("staff:")]                 # the attendance roster
        self.owner = torch.tensor(np.concatenate([[i] * len(e) for i, e in enumerate(emb)]), device=self.dev)
        self.templates = torch.from_numpy(np.concatenate(emb)).to(self.dev)        # [T,128]

    @torch.no_grad()
    def embed(self, aligned):
        """aligned: [A,3,112,112] BGR 0-255 (GPU) -> [A,128] L2-normalised. Input as OpenCV feeds SFace: RGB, 0-255."""
        x = aligned[:, [2, 1, 0]]
        x = x.half() if self.half else x.float()
        return F.normalize(self.net(x).flatten(1).float(), dim=1)

    @torch.no_grad()
    def __call__(self, aligned):
        """-> list of (student_id, score, runner-up score) per aligned face."""
        if not len(aligned):
            return []
        sims = self.embed(aligned) @ self.templates.T                                  # [A,T]
        per_student = torch.full((len(aligned), len(self.ids)), -1.0, device=self.dev)
        per_student.scatter_reduce_(1, self.owner.expand(len(aligned), -1), sims, reduce="amax")
        top = per_student.topk(min(2, per_student.shape[1]), dim=1)
        sc, ix = top.values.clamp(-1, 1).tolist(), top.indices.tolist()
        return [(self.ids[i[0]], s[0], s[1] if len(s) > 1 else -1.0) for i, s in zip(ix, sc)]


if __name__ == "__main__":
    import sys
    import cv2
    sys.path.insert(0, str(REPO))
    from module_sg3.sg3_core import SFaceRecognizer, load_config

    rng = np.random.default_rng(0)
    faces = [cv2.GaussianBlur(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), (0, 0), 2) for _ in range(6)]
    ours = Recogniser(staff_dir=None)
    ref = SFaceRecognizer({**load_config(), "gallery_dir": str(GALLERY)})
    ref.load()
    x = torch.from_numpy(np.stack(faces)).permute(0, 3, 1, 2).float().to(ours.dev)
    got = ours(x)
    want = [ref.match(f) for f in faces]
    got = [(g[0], g[1]) for g in got]
    for (a, s1), (b, s2) in zip(got, want):
        assert a == b and abs(s1 - s2) < 0.01, (a, s1, b, s2)
    assert ours(x[:0]) == []
    print(f"sg3_recognise self-check: OK ({len(got)} faces, same best match as SG-3, max score diff "
          f"{max(abs(s1 - s2) for (_, s1), (_, s2) in zip(got, want)):.4f})")
