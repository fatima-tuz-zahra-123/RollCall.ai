"""SG-3's SFace model run on the GPU, all faces of a frame in one FP16 batch.

Same ONNX file SG-3 uses, converted to PyTorch with onnx2torch. Embeddings match OpenCV's
FaceRecognizerSF.feature (cosine >= 0.99997 on 37 real CR #29 faces on the Jetson); matching and
the threshold stay SG-3's own (SFaceRecognizer.match_embedding). Jetson: 13 faces 163 ms (CPU) -> 13.5 ms.

    python integration/sface_gpu.py      # self-check against OpenCV (needs a CUDA GPU)
"""
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "module_sg3" / "models" / "face_recognition_sface_2021dec.onnx"


def available():
    try:
        import onnx2torch  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class SFaceGPU:
    def __init__(self, model=MODEL):
        import onnx
        import torch
        from onnx2torch import convert
        self.torch = torch
        self.net = convert(onnx.load(str(model))).eval().cuda().half()
        # no cudnn.benchmark: the batch size changes every frame, and re-tuning per size cost
        # 50 ms spikes and +1.6 GB RAM on the Jetson

    def embed(self, faces):
        """faces: list of aligned 112x112x3 BGR uint8 (SG-2 output) -> (N,128) float32, L2-normalised.
        Input = what OpenCV's blobFromImage(swapRB=True) gives SFace: RGB, 0-255, NCHW."""
        if not faces:
            return np.zeros((0, 128), np.float32)
        t = self.torch
        x = t.from_numpy(np.ascontiguousarray(np.stack(faces)[..., ::-1])).cuda().permute(0, 3, 1, 2).half()
        with t.no_grad():
            e = t.nn.functional.normalize(self.net(x).flatten(1).float(), dim=1)
        return e.cpu().numpy()


if __name__ == "__main__":
    import cv2
    assert available(), "needs torch with CUDA and onnx2torch"
    rng = np.random.default_rng(0)
    faces = [cv2.GaussianBlur(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), (0, 0), 2) for _ in range(8)]
    ref = np.stack([cv2.FaceRecognizerSF.create(str(MODEL), "").feature(f).flatten() for f in faces])
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    got = SFaceGPU().embed(faces)
    cos = (got * ref).sum(1)
    assert got.shape == (8, 128) and cos.min() > 0.999, cos
    assert SFaceGPU().embed([]).shape == (0, 128)
    print(f"sface_gpu self-check: OK (min cosine vs OpenCV {cos.min():.5f})")
