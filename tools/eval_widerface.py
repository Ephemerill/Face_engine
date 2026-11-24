"""WIDER FACE validation benchmark for the face detector (official protocol, ported).

    python tools/eval_widerface.py --configs scrfd_10g@640 scrfd_10g@1280 [--limit N]

Config syntax:  <model>@<W>[x<H>][+flip][+tiles]   e.g. scrfd_10g@640, scrfd_34g@1280, scrfd_10g@960+flip
Reports Easy/Medium/Hard AP (IoU 0.5, as in the paper tables) and, for the live operating threshold,
recall by ground-truth face size and precision - the numbers that matter for a camera.
Predictions are cached in data/bench/widerface/cache/<config>.npz.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "data" / "bench" / "widerface"


# ----------------------------------------------------------------------------------------------- protocol
def bbox_overlaps(boxes, gt):
    """IoU matrix with the +1 pixel convention of the official tool. boxes/gt: x1,y1,x2,y2."""
    iw = np.minimum(boxes[:, None, 2], gt[None, :, 2]) - np.maximum(boxes[:, None, 0], gt[None, :, 0]) + 1
    ih = np.minimum(boxes[:, None, 3], gt[None, :, 3]) - np.maximum(boxes[:, None, 1], gt[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    ab = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    ag = (gt[:, 2] - gt[:, 0] + 1) * (gt[:, 3] - gt[:, 1] + 1)
    return inter / (ab[:, None] + ag[None, :] - inter)


def image_eval(pred, gt, ignore, iou_thresh):
    """pred: Nx5 (x,y,w,h,score) sorted by score desc; gt: Mx4 (x,y,w,h); ignore: M (1 = counted)."""
    p, g = pred.copy(), gt.copy()
    p[:, 2] += p[:, 0]
    p[:, 3] += p[:, 1]
    g[:, 2] += g[:, 0]
    g[:, 3] += g[:, 1]
    overlaps = bbox_overlaps(p[:, :4], g)
    pred_recall = np.zeros(len(p))
    recall_list = np.zeros(len(g))
    proposal_list = np.ones(len(p))
    for h in range(len(p)):
        mi = overlaps[h].argmax()
        if overlaps[h, mi] >= iou_thresh:
            if ignore[mi] == 0:
                recall_list[mi] = -1
                proposal_list[h] = -1
            elif recall_list[mi] == 0:
                recall_list[mi] = 1
        pred_recall[h] = (recall_list == 1).sum()
    return pred_recall, proposal_list


def img_pr_info(thresh_num, pred, proposal_list, pred_recall):
    # vectorised form of the official per-threshold loop (pred is sorted by score, descending)
    thresh = 1 - (np.arange(thresh_num) + 1) / thresh_num
    n = np.searchsorted(-pred[:, 4], -thresh, side="right")          # predictions with score >= thresh
    cum = np.concatenate([[0], np.cumsum(proposal_list == 1)])
    pr = np.zeros((thresh_num, 2))
    pr[:, 0] = cum[n]
    pr[:, 1] = np.where(n > 0, pred_recall[np.maximum(n - 1, 0)], 0)
    return pr


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def load_gt():
    from scipy.io import loadmat
    gt = loadmat(str(BENCH / "ground_truth" / "wider_face_val.mat"))
    sets = {k: loadmat(str(BENCH / "ground_truth" / f"wider_{k}_val.mat"))["gt_list"] for k in ("easy", "medium", "hard")}
    return gt["face_bbx_list"], gt["event_list"], gt["file_list"], sets


def evaluate(preds: dict, iou_thresh=0.5, thresh_num=1000):
    """preds: {event: {image_name: Nx5 (x,y,w,h,score)}} -> {easy, medium, hard} AP."""
    facebox_list, event_list, file_list, sets = load_gt()
    allscores = np.concatenate([v[:, 4] for e in preds.values() for v in e.values() if len(v)] or [np.zeros(1)])
    lo, hi = allscores.min(), allscores.max()
    aps = {}
    for name, gt_list in sets.items():
        count_face = 0
        pr_curve = np.zeros((thresh_num, 2))
        for i in range(len(event_list)):
            event = str(event_list[i][0][0])
            for j in range(len(file_list[i][0])):
                img = str(file_list[i][0][j][0][0])
                gt_boxes = facebox_list[i][0][j][0].astype(float)
                keep = gt_list[i][0][j][0]
                count_face += len(keep)
                pred = preds.get(event, {}).get(img, np.zeros((0, 5)))
                if len(gt_boxes) == 0 or len(pred) == 0:
                    continue
                pred = pred[np.argsort(-pred[:, 4])].astype(float)
                pred[:, 4] = (pred[:, 4] - lo) / (hi - lo + 1e-12)
                ignore = np.zeros(len(gt_boxes))
                if len(keep):
                    ignore[keep.ravel() - 1] = 1
                pred_recall, proposal_list = image_eval(pred, gt_boxes, ignore, iou_thresh)
                pr_curve += img_pr_info(thresh_num, pred, proposal_list, pred_recall)
        prec = pr_curve[:, 1] / np.maximum(pr_curve[:, 0], 1e-12)
        rec = pr_curve[:, 1] / count_face
        aps[name] = voc_ap(rec, prec)
    return aps


def operating_point(preds: dict, conf: float, det_scale: dict):
    """At the live confidence threshold: recall by gt size (in detector-input pixels) and precision.
    Uses the 'hard' keep list (all valid faces) so heavily blurred/invalid gt boxes are not counted."""
    facebox_list, event_list, file_list, sets = load_gt()
    buckets = [(8, 16), (16, 32), (32, 64), (64, 1e9)]
    hit = np.zeros(len(buckets))
    tot = np.zeros(len(buckets))
    tp = fp = 0
    for i in range(len(event_list)):
        event = str(event_list[i][0][0])
        for j in range(len(file_list[i][0])):
            img = str(file_list[i][0][j][0][0])
            gt = facebox_list[i][0][j][0].astype(float)
            keep = sets["hard"][i][0][j][0].ravel() - 1
            pred = preds.get(event, {}).get(img, np.zeros((0, 5)))
            pred = pred[pred[:, 4] >= conf] if len(pred) else pred
            if len(gt) == 0:
                fp += len(pred)
                continue
            g = gt.copy()
            g[:, 2] += g[:, 0]
            g[:, 3] += g[:, 1]
            valid = np.zeros(len(gt), bool)
            valid[keep] = True
            matched = np.zeros(len(gt), bool)
            if len(pred):
                p = pred[np.argsort(-pred[:, 4])].copy()
                p[:, 2] += p[:, 0]
                p[:, 3] += p[:, 1]
                ov = bbox_overlaps(p[:, :4], g)
                for h in range(len(p)):
                    mi = ov[h].argmax()
                    if ov[h, mi] >= 0.5:
                        if not valid[mi]:
                            continue          # ignored gt: neither TP nor FP
                        if not matched[mi]:
                            matched[mi] = True
                            tp += 1
                    else:
                        fp += 1
            sc = det_scale.get((event, img), 1.0)
            size = gt[:, 3] * sc          # gt face height in detector-input pixels
            for b, (lo, hi) in enumerate(buckets):
                m = valid & (size >= lo) & (size < hi)
                tot[b] += m.sum()
                hit[b] += (m & matched).sum()
    return dict(recall={f"{int(lo)}-{'inf' if hi > 1e8 else int(hi)}px": (hit[b] / max(tot[b], 1), int(tot[b]))
                        for b, (lo, hi) in enumerate(buckets)},
                precision=tp / max(tp + fp, 1), tp=int(tp), fp=int(fp))


# ----------------------------------------------------------------------------------------------- detectors
def build(config: str, devices: str):
    from faceengine.faces import SCRFD, nms_faces
    name, _, rest = config.partition("@")
    parts = rest.split("+")
    wh = parts[0].split("x")
    size = (int(wh[0]), int(wh[1])) if len(wh) == 2 else int(wh[0])
    opts = set(parts[1:])
    det = SCRFD(devices, size=size, conf=0.02, nms=0.4, model=f"{name}.onnx")

    def run(img):
        boxes, scores, kps = det.infer(img, 0.02)
        if "flip" in opts:
            b2, s2, k2 = det.infer(img[:, ::-1], 0.02)
            w = img.shape[1]
            b2 = b2.copy()
            b2[:, [0, 2]] = w - b2[:, [2, 0]]
            boxes, scores = np.concatenate([boxes, b2]), np.concatenate([scores, s2])
            kps = np.concatenate([kps, k2])
        keep = nms_faces(boxes, scores, kps, 0.02, 0.4)
        return boxes[keep], scores[keep]
    scale = lambda w, h: min(det.w / w, det.h / h)   # noqa: E731
    return run, scale


def predict(config: str, devices: str, limit: int | None):
    cache = BENCH / "cache" / (config.replace("@", "_at_").replace("+", "_") + (f"_n{limit}" if limit else "") + ".npz")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["preds"].item(), z["scales"].item(), float(z["ms"])
    run, scale = build(config, devices)
    _, event_list, file_list, _ = load_gt()
    preds, scales, ts, n = {}, {}, [], 0
    for i in range(len(event_list)):
        event = str(event_list[i][0][0])
        preds[event] = {}
        for j in range(len(file_list[i][0])):
            name = str(file_list[i][0][j][0][0])
            if limit and n >= limit:
                continue
            img = cv2.imread(str(BENCH / "WIDER_val" / "images" / event / f"{name}.jpg"))
            t = time.perf_counter()
            boxes, scores = run(img)
            ts.append((time.perf_counter() - t) * 1000)
            preds[event][name] = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2], scores] if len(boxes) else np.zeros((0, 5))
            scales[(event, name)] = scale(img.shape[1], img.shape[0])
            n += 1
    ms = float(np.median(ts))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, preds=np.array(preds, dtype=object), scales=np.array(scales, dtype=object), ms=ms)
    return preds, scales, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["scrfd_10g@640"])
    ap.add_argument("--devices", default="trt:0,ort:cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--conf", type=float, default=0.5)
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.WARNING)
    for c in a.configs:
        preds, scales, ms = predict(c, a.devices, a.limit)
        aps = evaluate(preds) if not a.limit else {}
        op = operating_point(preds, a.conf, scales)
        rec = "  ".join(f"{k} {v[0] * 100:5.1f}% (n={v[1]})" for k, v in op["recall"].items())
        print(f"{c:22s} " + (f"AP easy {aps['easy'] * 100:.2f} medium {aps['medium'] * 100:.2f} hard {aps['hard'] * 100:.2f} | "
                             if aps else "") + f"{ms:5.1f} ms/img", flush=True)
        print(f"{'':22s} @conf {a.conf}: recall by face height  {rec}  | precision {op['precision'] * 100:.2f}% (fp {op['fp']})", flush=True)


if __name__ == "__main__":
    main()
