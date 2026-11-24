"""Learned face-image-quality models on 112x112 ArcFace-aligned chips.

  eDifFIQA (L: IResNet-100, T: MobileFaceNet) - Babnik et al., TBIOM 2024; best overall in the
      PreFIQs (CVPRW 2026) cross-method benchmark. Predicts recognition utility (higher = better).
  OFIQ face-occlusion segmentation - from the ISO/IEC 29794-5 reference implementation (OFIQ);
      per-pixel face-vs-occluder mask (hands, objects, hair, other people). We report the fraction
      of the expected face area that is occluded.
"""
from __future__ import annotations

import cv2
import numpy as np

from .backends import Model
from .config import MODELS

# ArcFace chip -> OFIQ 616x616 aligned frame (similarity fit of the two landmark templates), then
# OFIQ's 96px crop on every side (424x424) resized to the 224x224 network input.
_S, _TX, _TY = 3.1966, 129.10, 106.81
_M_OCC = (np.float32([[_S, 0, _TX - 96], [0, _S, _TY - 96]]) * (224 / 424.0)).astype(np.float32)


def _face_region_224():
    """Expected face area (chip ellipse brows..chin) mapped into the 224 occlusion-net frame."""
    m = np.zeros((112, 112), np.uint8)
    cv2.ellipse(m, (56, 66), (34, 42), 0, 0, 360, 1, -1)
    return cv2.warpAffine(m, _M_OCC, (224, 224), flags=cv2.INTER_NEAREST).astype(bool)


class LearnedQuality:
    def __init__(self, devices: str, models=("ediffiqa_L", "occlusion")):
        self.models = {}
        if "ediffiqa_L" in models:
            self.models["ediffiqa_L"] = Model(MODELS / "ediffiqa_L.onnx", devices, (1, 3, 112, 112), name="ediffiqa_L")
        if "ediffiqa_T" in models:
            self.models["ediffiqa_T"] = Model(MODELS / "ediffiqa_T.onnx", devices, (1, 3, 112, 112), name="ediffiqa_T")
        if "occlusion" in models:
            self.models["occlusion"] = Model(MODELS / "ofiq_occlusion.onnx", devices, (1, 3, 224, 224), name="ofiq_occ")
            self.face224 = _face_region_224()

    @staticmethod
    def _prep_fiqa(chip):
        x = cv2.cvtColor(chip, cv2.COLOR_BGR2RGB).astype(np.float32)
        return np.ascontiguousarray(((x / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None])

    def occlusion_mask(self, chip) -> np.ndarray:
        """Boolean 224x224 mask, True = occluded pixel (OFIQ convention: logit >= 0 is face)."""
        x = cv2.warpAffine(chip, _M_OCC, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        blob = cv2.dnn.blobFromImage(x, 1 / 255.0, (224, 224), 0, swapRB=True)
        out = self.models["occlusion"](blob)[-1].reshape(224, 224)
        return out < 0

    def score(self, chip) -> dict:
        r = {}
        if "ediffiqa_L" in self.models or "ediffiqa_T" in self.models:
            x = self._prep_fiqa(chip)
            for k in ("ediffiqa_L", "ediffiqa_T"):
                if k in self.models:
                    r[k] = float(self.models[k](x)[0].ravel()[0])
        if "occlusion" in self.models:
            occ = self.occlusion_mask(chip)
            r["occlusion"] = float(occ[self.face224].mean())
            back = cv2.invertAffineTransform(_M_OCC)
            r["_occ_mask"] = cv2.warpAffine(occ.astype(np.uint8), back, (112, 112), flags=cv2.INTER_NEAREST)
        return r
