"""SG-1 face detection, our own runtime code.

Model: YOLOv12n-face (SG-1's weights, WIDER FACE), exported once to ONNX, run as a PyTorch module on the GPU in FP16.
Only the weights come from Ultralytics; resize, decode and NMS are ours, so the library is not needed at runtime.
(Licence note: the weights are AGPL-3.0; a licence-clean detector is a separate decision, see README.)

    frame (BGR uint8, any size)
      -> resize on the GPU so the long side = imgsz, pad to a multiple of 32 (grey 114), RGB, /255
      -> model -> [5, anchors] = cx, cy, w, h, score
      -> score > conf, NMS at IoU 0.7, undo the resize -> V1 faces [{"box": [x, y, w, h], "det_conf"}]

    python industry/sg1_detect.py <video> [frame]    # self-check: compare with the Ultralytics runtime
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

ONNX = Path(__file__).resolve().parents[1] / "module_sg1" / "weights" / "yolov12n-face.onnx"


class FaceDetector:
    def __init__(self, onnx_path=ONNX, imgsz=1280, conf=0.25, iou=0.7, device=None):
        import onnx
        from onnx2torch import convert
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = self.dev.type == "cuda"
        net = convert(onnx.load(str(onnx_path))).eval().to(self.dev)
        self.net = net.half() if self.half else net
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    @torch.no_grad()
    def __call__(self, frame):
        """frame: HxWx3 uint8 BGR, numpy or already a GPU tensor (then shared with SG-2, uploaded once)."""
        h, w = frame.shape[:2]
        r = self.imgsz / max(h, w)
        nh, nw = round(h * r), round(w * r)
        ph, pw = -nh % 32, -nw % 32                                   # pad to stride 32, split like the letterbox
        top, left = ph // 2, pw // 2
        x = frame if torch.is_tensor(frame) else torch.from_numpy(frame).to(self.dev)   # HWC uint8 BGR, on the GPU
        x = x.permute(2, 0, 1)[[2, 1, 0]].unsqueeze(0)                                  # -> RGB, NCHW
        x = F.interpolate(x.half() if self.half else x.float(), size=(nh, nw), mode="bilinear", align_corners=False)
        x = F.pad(x, (left, pw - left, top, ph - top), value=114.0) / 255.0
        p = self.net(x)[0].float()                                    # [5, anchors]
        keep = p[4] > self.conf
        p = p[:, keep]
        if not p.shape[1]:
            return []
        cx, cy, bw, bh, s = p
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        i = torchvision.ops.nms(boxes, s, self.iou)[:1000]
        boxes, s = boxes[i], s[i]
        boxes -= torch.tensor([left, top, left, top], device=boxes.device)
        boxes /= r
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        b, s = boxes.cpu().numpy(), s.cpu().numpy()
        return [{"box": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "det_conf": float(c)}
                for (x1, y1, x2, y2), c in zip(b, s) if x2 > x1 and y2 > y1]


if __name__ == "__main__":
    import sys
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integration"))
    from sg1_adapter import SG1Detector

    video, n0 = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 52500
    cap = cv2.VideoCapture(video)
    ours, ref = FaceDetector(), SG1Detector()
    worst, total, matched = 0.0, 0, 0
    for f in (n0, n0 + 2500, n0 + 5000):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        a = np.array([d["box"] for d in ours(frame)]).reshape(-1, 4)
        b = np.array([d["box"] for d in ref(frame)]).reshape(-1, 4)
        total += len(b)
        if len(a) and len(b):
            d = np.abs(b[:, None] - a[None]).max(-1).min(1)           # each reference box -> nearest of ours
            matched += int((d < 2).sum())
            worst = max(worst, float(d[d < 2].max()) if (d < 2).any() else 0)
        print(f"frame {f}: ours {len(a)} faces, Ultralytics {len(b)}")
    print(f"matched within 2 px: {matched}/{total}, worst matched offset {worst:.2f} px")
    assert matched >= 0.97 * total, "our runtime disagrees with the reference"
    print("sg1_detect self-check: OK")
