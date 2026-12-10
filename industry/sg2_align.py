"""SG-2 quality + alignment on the GPU, all faces of a frame in one batch. Same method, gates and thresholds as
module_sg2/sg2_quality.py with config cctv_v3 (EXP-6b); only the execution changes:

  cheap gates (det_conf, size)  -> ROI crops of every face in one roi_align call (scale + shift, 160x160)
  -> YuNet on the whole batch, our own decode (OpenCV's FaceDetectorYN decode for the 2023mar model) + NMS
  -> keep the detection nearest the ROI centre, inside the box -> 5 landmarks -> yaw / pitch gates
  -> least-squares similarity onto the ArcFace template, using all 5 points (the CPU version used OpenCV's
     LMEDS, which with only 5 points sometimes keeps 2 and drops 3 as 'outliers': on 4 of 63 real faces its fit
     was worse, up to 17 px vs 9 px) -> warp 112x112 from the full-resolution frame
  -> blur (Laplacian variance), brightness, saturation on the GPU -> gates -> quality score

Faces never leave the GPU: the aligned batch goes straight to SG-3.

    python industry/sg2_align.py <video>      # self-check against module_sg2 on real frames
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "module_sg2" / "config" / "cctv_v3.json"
YUNET = REPO / "module_sg2" / "models" / "face_detection_yunet_2023mar.onnx"
TEMPLATE_112 = torch.tensor([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]])
LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def similarity(src, dst):
    """Batched least-squares similarity (Umeyama): src, dst [K,5,2] -> M [K,2,3] with dst ~ M @ [src, 1]."""
    ms, md = src.mean(1, keepdim=True), dst.mean(1, keepdim=True)
    s0, d0 = src - ms, dst - md
    var = (s0 ** 2).sum((1, 2))
    a = (s0 * d0).sum((1, 2)) / var                                     # scale * cos
    b = (s0[..., 0] * d0[..., 1] - s0[..., 1] * d0[..., 0]).sum(1) / var  # scale * sin
    R = torch.stack([torch.stack([a, -b], 1), torch.stack([b, a], 1)], 1)
    t = md.squeeze(1) - (R @ ms.squeeze(1).unsqueeze(-1)).squeeze(-1)
    return torch.cat([R, t.unsqueeze(-1)], 2)


class FaceAligner:
    def __init__(self, cfg_path=CONFIG, device=None):
        import onnx
        from onnx2torch import convert
        self.cfg = json.loads(Path(cfg_path).read_text())
        self.g, lf = self.cfg["gates"], self.cfg["landmark_fallback"]
        self.S, self.pad, self.min_score = int(lf["roi_size"]), float(lf["pad"]), float(lf["min_score"])
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.yunet = convert(onnx.load(str(YUNET))).eval().to(self.dev)
        self.tmpl, self.lap = TEMPLATE_112.to(self.dev), LAPLACE.to(self.dev)

    def _landmarks(self, roi):
        """roi [K,3,S,S] BGR 0-255 -> landmarks in ROI pixels [K,5,2], score [K] (NaN rows = no face)."""
        K, S = len(roi), self.S
        out = self.yunet(roi)
        boxes, scores, kps, owner = [], [], [], []
        for i, st in enumerate((8, 16, 32)):
            n = S // st
            cls, obj, bb, kp = (o.reshape(K, n * n, -1) for o in (out[i], out[3 + i], out[6 + i], out[9 + i]))
            sc = (cls.clamp(0, 1) * obj.clamp(0, 1)).sqrt()[..., 0]
            r, c = torch.meshgrid(torch.arange(n, device=roi.device), torch.arange(n, device=roi.device), indexing="ij")
            c, r = c.reshape(1, -1).float(), r.reshape(1, -1).float()
            cx, cy = (c + bb[..., 0]) * st, (r + bb[..., 1]) * st
            w, h = bb[..., 2].exp() * st, bb[..., 3].exp() * st
            boxes.append(torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1))
            kps.append(torch.stack([(kp[..., 0::2] + c[..., None]) * st, (kp[..., 1::2] + r[..., None]) * st], -1))
            scores.append(sc)
            owner.append(torch.arange(K, device=roi.device)[:, None].expand(K, n * n))
        boxes, scores, kps, owner = (torch.cat(v, 1).flatten(0, 1) for v in (boxes, scores, kps, owner))
        keep = scores >= self.min_score
        boxes, scores, kps, owner = boxes[keep], scores[keep], kps[keep], owner[keep]
        keep = torchvision.ops.batched_nms(boxes, scores, owner, 0.3)
        boxes, scores, kps, owner = boxes[keep], scores[keep], kps[keep], owner[keep]
        lmk = torch.full((K, 5, 2), float("nan"), device=roi.device)
        best = torch.full((K,), float("nan"), device=roi.device)
        dist = ((boxes[:, :2] + boxes[:, 2:]) / 2 - S / 2).norm(dim=1)
        for k in owner.unique().tolist():                                  # nearest-to-centre detection per ROI
            j = torch.nonzero(owner == k)[:, 0]
            j = j[dist[j].argmin()]
            lmk[k], best[k] = kps[j], scores[j]
            self._centre[k] = ((boxes[j, :2] + boxes[j, 2:]) / 2 - S / 2).abs().max()
        return lmk, best

    @torch.no_grad()
    def __call__(self, frame_gpu, faces):
        """frame_gpu: [H,W,3] uint8 BGR on the GPU. faces: V1 list from SG-1.
        Returns (results, aligned) - results: one dict per face (accept, reason, quality, metrics, landmarks);
        aligned: [A,3,112,112] float BGR 0-255 on the GPU for the accepted faces, in order."""
        g, S = self.g, self.S
        res = [{"accept": False, "reason": None, "quality": 0.0, "landmarks": None,
                "metrics": {"face_px": float(min(f["box"][2], f["box"][3])), "det_conf": float(f["det_conf"])}}
               for f in faces]
        for r in res:
            if r["metrics"]["det_conf"] < g["min_det_conf"]:
                r["reason"] = "low_det_conf"
            elif r["metrics"]["face_px"] < g["min_face_px"]:
                r["reason"] = "too_small"
        todo = [i for i, r in enumerate(res) if r["reason"] is None]
        empty = torch.zeros((0, 3, 112, 112), device=self.dev)
        if not todo:
            return res, empty
        img = frame_gpu.permute(2, 0, 1).unsqueeze(0).float()             # [1,3,H,W] BGR
        H, W = frame_gpu.shape[:2]
        b = torch.tensor([faces[i]["box"] for i in todo], device=self.dev, dtype=torch.float32)
        side = b[:, 2:].max(1).values * (1 + 2 * self.pad)
        s = S / side
        x1 = b[:, 0] + b[:, 2] / 2 - side / 2 + 0.5 - 0.5 / s               # matches cv2.warpAffine pixel centres
        y1 = b[:, 1] + b[:, 3] / 2 - side / 2 + 0.5 - 0.5 / s
        rois = torch.stack([torch.zeros_like(x1), x1, y1, x1 + side, y1 + side], 1)
        roi = torchvision.ops.roi_align(img, rois, (S, S), 1.0, 1, aligned=True).round()
        self._centre = torch.full((len(todo),), float("inf"), device=self.dev)
        lmk_roi, lscore = self._landmarks(roi)
        tx = S / 2 - s * (b[:, 0] + b[:, 2] / 2)
        ty = S / 2 - s * (b[:, 1] + b[:, 3] / 2)
        lmk = (lmk_roi - torch.stack([tx, ty], 1)[:, None]) / s[:, None, None]
        found = torch.isfinite(lmk_roi[:, 0, 0]) & (self._centre <= s * b[:, 2:].max(1).values / 2)
        # yaw / pitch proxies (roll-invariant), same formulas as module_sg2
        e = lmk[:, 1] - lmk[:, 0]
        ed = e.norm(dim=1) + 1e-6
        eye_mid, mouth_mid = (lmk[:, 0] + lmk[:, 1]) / 2, (lmk[:, 3] + lmk[:, 4]) / 2
        yaw = ((lmk[:, 2] - eye_mid) * e).sum(1) / ed / ed
        nrm = torch.stack([-e[:, 1], e[:, 0]], 1) / ed[:, None]
        pitch = ((lmk[:, 2] - eye_mid) * nrm).sum(1) / (((mouth_mid - eye_mid) * nrm).sum(1) + 1e-6)
        ok = found & (yaw.abs() <= g["max_abs_yaw"]) & ((pitch - 0.495).abs() <= g["max_pitch_dev"])
        # align the survivors from the full-resolution frame (border = replicate, like the CPU version)
        idx = torch.nonzero(ok)[:, 0]
        aligned = empty
        if len(idx):
            M = similarity(lmk[idx], self.tmpl.expand(len(idx), 5, 2))
            A = torch.cat([M, torch.tensor([[[0., 0., 1.]]], device=self.dev).expand(len(idx), 1, 3)], 1).inverse()[:, :2]
            v, u = torch.meshgrid(torch.arange(112., device=self.dev), torch.arange(112., device=self.dev), indexing="ij")
            pts = torch.stack([u, v, torch.ones_like(u)], -1).view(1, -1, 3)              # dst pixel centres
            src = pts @ A.transpose(1, 2)                                                 # [K,112*112,2] frame pixels
            grid = torch.stack([(2 * src[..., 0] + 1) / W - 1, (2 * src[..., 1] + 1) / H - 1], -1).view(-1, 112, 112, 2)
            aligned = torch.cat([F.grid_sample(img, grid[k:k + 1], mode="bilinear", padding_mode="border",
                                               align_corners=False) for k in range(len(idx))]).round().clamp(0, 255)
            gray = (aligned[:, 0] * 0.114 + aligned[:, 1] * 0.587 + aligned[:, 2] * 0.299).round().unsqueeze(1)
            lap = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="reflect"), self.lap)
            blur, bright = lap.flatten(1).var(1, unbiased=False), gray.flatten(1).mean(1)
            sat = ((gray < 10) | (gray > 245)).float().flatten(1).mean(1)
        lmk_c, yaw_c, pitch_c, ls_c = lmk.cpu().numpy(), yaw.cpu().numpy(), pitch.cpu().numpy(), lscore.cpu().numpy()
        found_c, ok_c = found.cpu().numpy(), ok.cpu().numpy()
        metr = [] if not len(idx) else list(zip(*(t.cpu().numpy() for t in (blur, bright, sat))))
        keep, q = [], self.cfg["quality_ref"]
        k = 0
        lo, hi = g["brightness_range"]
        for j, i in enumerate(todo):
            r, m = res[i], res[i]["metrics"]
            m["lmk_source"] = "yunet_roi" if found_c[j] else None
            if not found_c[j]:
                r["reason"] = "no_landmarks"
                continue
            m.update(yaw=float(yaw_c[j]), pitch=float(pitch_c[j]), lmk_score=float(ls_c[j]))
            r["landmarks"] = lmk_c[j].tolist()
            if not ok_c[j]:
                r["reason"] = "pose"
                continue
            m["blur"], m["brightness"], m["sat_frac"] = (float(v) for v in metr[k])
            k += 1
            if not lo <= m["brightness"] <= hi or (g.get("max_sat_frac") is not None and m["sat_frac"] > g["max_sat_frac"]):
                r["reason"] = "illumination"
            elif m["blur"] < g["min_blur"]:
                r["reason"] = "blurry"
            else:
                r["accept"] = True
                r["quality"] = round(float(np.mean([min(1.0, m["blur"] / q["blur"]), min(1.0, m["face_px"] / q["face_px"]),
                                                    max(0.0, 1 - abs(m["yaw"]) / q["yaw"]),
                                                    max(0.0, 1 - abs(m["brightness"] - 128) / 128) * (1 - m["sat_frac"])])), 4)
                keep.append(k - 1)
        return res, aligned[keep] if keep else empty


if __name__ == "__main__":
    import sys
    import time
    import cv2
    sys.path[:0] = [str(REPO / "module_sg2"), str(REPO / "industry")]
    import sg2_quality
    from sg1_detect import FaceDetector

    cap = cv2.VideoCapture(sys.argv[1])
    det, ours = FaceDetector(), FaceAligner()
    cfg = sg2_quality.load_config(CONFIG)
    same = total = lmeds_bad = 0
    lmk_err, pix_err, t_ref, t_ours = [], [], 0.0, 0.0
    T = TEMPLATE_112.numpy()
    for f0 in (52500, 55000, 57500, 60000, 70000):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        _, frame = cap.read()
        faces = det(frame)
        t = time.perf_counter()
        ref = sg2_quality.process_frame(frame, faces, cfg)["results"]
        t_ref += time.perf_counter() - t
        fg = torch.from_numpy(frame).to(ours.dev)
        if ours.dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        res, al = ours(fg, faces)
        if ours.dev.type == "cuda":
            torch.cuda.synchronize()
        t_ours += time.perf_counter() - t
        al = al.permute(0, 2, 3, 1).cpu().numpy()
        k = 0
        for a, b in zip(ref, res):
            total += 1
            same += (a["accept"], a["reason"]) == (b["accept"], b["reason"])
            if a.get("landmarks") is not None and b["landmarks"] is not None:
                lmk_err.append(np.abs(np.array(a["landmarks"]) - np.array(b["landmarks"])).max())
            if b["accept"]:
                L = np.float32(b["landmarks"])
                M = similarity(torch.tensor(L)[None], TEMPLATE_112[None])[0].numpy()
                want = cv2.warpAffine(frame, M, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                pix_err.append(np.abs(want.astype(float) - al[k]).max())
                Ml, _ = cv2.estimateAffinePartial2D(L, T, method=cv2.LMEDS)
                fit = lambda M: np.abs(np.c_[L, np.ones(5)] @ M.T - T).max()
                lmeds_bad += fit(Ml) > fit(M) + 1
                k += 1
    print(f"same accept/reason: {same}/{total}   landmark error vs CPU SG-2: median {np.median(lmk_err):.2f} px, "
          f"p95 {np.percentile(lmk_err, 95):.2f} px")
    print(f"aligned faces vs OpenCV warpAffine with the same fit: max pixel error {max(pix_err):.0f} (of 255), "
          f"mean {np.mean(pix_err):.2f}, {len(pix_err)} faces")
    print(f"CPU SG-2's LMEDS fit was >1 px worse than least squares on {lmeds_bad}/{len(pix_err)} accepted faces")
    print(f"time for 5 frames: CPU SG-2 {t_ref * 1000:.0f} ms, ours {t_ours * 1000:.0f} ms on {ours.dev}")
    assert same >= 0.95 * total and np.mean(pix_err) <= 2
    print("sg2_align self-check: OK")
