"""N5 per-image metrics. Keep these records in private storage."""

import numpy as np


def _n5_contour(mask):
    """Four-neighbour inner contour, with background outside the image."""
    interior = np.zeros_like(mask, dtype=bool)
    interior[1:-1, 1:-1] = (mask[1:-1, 1:-1] & mask[:-2, 1:-1] &
                            mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:])
    indices = np.flatnonzero(mask & ~interior)
    return np.column_stack(np.divmod(indices, mask.shape[1]))


def _n5_pair(pred, truth, count):
    """Native Dice, IoU, BF2 and pooled bidirectional HD95, in that order."""
    target = int(np.count_nonzero(truth))
    if not target or not count:
        overlap = float(target == count)
        return overlap, overlap, None, None
    from scipy.spatial import cKDTree

    intersection = int(np.count_nonzero(pred & truth))
    pred_edge, true_edge = _n5_contour(pred), _n5_contour(truth)
    forward = cKDTree(true_edge).query(pred_edge)[0]
    reverse = cKDTree(pred_edge).query(true_edge)[0]
    hd95 = float(np.percentile(np.concatenate((forward, reverse)), 95))
    precision, recall = float(np.mean(forward <= 2)), float(np.mean(reverse <= 2))
    bf = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return 2 * intersection / (count + target), intersection / (count + target - intersection), bf, hd95


def _n5_fp100(pred):
    """Exact fallback for controls whose total and solid-block checks are inconclusive."""
    import cv2

    stats = cv2.connectedComponentsWithStats(
        np.ascontiguousarray(pred, dtype=np.uint8), connectivity=8)[2]
    return float(np.any(stats[1:, cv2.CC_STAT_AREA] >= 100))


def score(logits, masks, shapes, *, include_fp100=False):
    """Return per-frame dictionaries in input order, without saving any masks.

    logits is a floating B x 1 x 256 x 256 torch tensor. Each native (H,W)
    reference in masks is binary or None for a healthy control. Supply the
    native (H,W) for every frame in shapes. The caller validates eligibility.

    empty and area refer to the prediction, with area divided by H*W.
    Controls have null overlap and contour scores. Contour scores are also
    null if either mask is empty. Optional fp100 applies only to controls.
    """
    import torch
    import torch.nn.functional as F

    n = len(masks)
    if (len(shapes) != n or logits.shape != (n, 1, 256, 256)
            or not logits.is_floating_point()):
        raise ValueError("Expected B floating 1x256x256 logits, masks and native shapes")
    if not n:
        return []
    groups = {}
    for i, (height, width) in enumerate(shapes):
        shape = (int(height), int(width))
        if min(shape) < 1 or (masks[i] is not None and masks[i].shape != shape):
            raise ValueError(f"Invalid native shape at batch index {i}")
        groups.setdefault(shape, []).append(i)

    x = logits.detach().float()
    finite = torch.isfinite(x).flatten(1).all(dim=1)
    rows = [None] * n
    for shape, ids in groups.items():
        # Consecutive frames with the same size need no gather.
        idx = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
        native = F.interpolate(x[idx], size=shape, mode="bilinear", align_corners=False)
        pred = native[:, 0] >= 0
        counts = pred.sum(dim=(1, 2), dtype=torch.int32)
        # A filled 10x10 block proves the presence of an 8-connected region
        # of size >=100. Absence of a filled block proves nothing.
        if include_fp100 and min(shape) >= 10 and any(masks[i] is None for i in ids):
            solid = (F.max_pool2d(-native, 10, stride=10) <= 0).flatten(1).any(dim=1)
        else:
            solid = torch.zeros_like(counts, dtype=torch.bool)
        summary = torch.stack((counts, solid.int(), finite[idx].int()), dim=1).cpu().tolist()
        del native

        # Only transfer native masks for nonempty positive pairs and unresolved controls.
        needed = []
        for j, (i, (count, block, valid)) in enumerate(zip(ids, summary)):
            if not valid:
                raise ValueError(f"Nonfinite logits at batch index {i}")
            row = dict(dice=None, iou=None, bf=None, hd95=None,
                       empty=float(count == 0), area=count / (shape[0] * shape[1]))
            if include_fp100:
                row["fp100"] = None
            if masks[i] is not None:
                if count:
                    needed.append(j)
                else:
                    row["dice"] = row["iou"] = float(not np.any(masks[i]))
            elif include_fp100:
                if block or count < 100:
                    row["fp100"] = float(block)
                else:
                    needed.append(j)
            rows[i] = row
        if needed:
            selected = pred if len(needed) == len(ids) else pred[needed]
            for j, binary in zip(needed, selected.cpu().numpy()):
                i = ids[j]
                row = rows[i]
                if masks[i] is None:
                    row["fp100"] = _n5_fp100(binary)
                else:
                    truth = np.asarray(masks[i], dtype=bool)
                    row["dice"], row["iou"], row["bf"], row["hd95"] = _n5_pair(
                        binary, truth, summary[j][0])
    return rows


def self_test(device):
    """Synthetic, deterministic checks on the worker before opening either dataset."""
    import torch

    truth = np.zeros((256, 256), dtype=bool)
    truth[0, 0] = True
    masks = [truth, None, None, truth, None, None, None, truth, None, truth]
    shapes = [(256, 256)] * len(masks)
    shapes[1] = (256, 512)
    x = torch.full((len(masks), 1, 256, 256), -1.0, device=device)
    x[0, 0, 0, 0] = x[0, 0, 0, 3] = 1.0  # Directed distances [0,3] and [0].
    x[1, 0, 0, 0] = 9.0  # Three pixels after bilinear logit interpolation.
    x[2, 0].zero_()  # A score of exactly zero is foreground.
    x[4, 0].diagonal()[:100].fill_(1.0)  # Exactly 100, connected only diagonally.
    x[5, 0, :2, :25] = x[5, 0, 3:5, :25] = 1.0  # Two components of 50.
    x[6, 0, 10:20, 10:20] = 1.0
    x[7, 0, 0, 2] = 1.0
    x[9, 0, 1, 2] = 1.0
    rows = score(x, masks, shapes, include_fp100=True)
    checks = (
        [r["fp100"] for r in rows] == [None, 0., 1., None, 1., 0., 1., None, 0., None],
        [r["empty"] for r in rows] == [0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
        rows[0]["dice"] == rows[0]["bf"] == 2 / 3 and rows[0]["iou"] == .5,
        abs(rows[0]["hd95"] - 2.7) < 1e-10,
        rows[1]["area"] == 3 / (256 * 512) and rows[2]["area"] == 1.0,
        all(rows[2][key] is None for key in ("dice", "iou", "bf", "hd95")),
        rows[3]["dice"] == rows[3]["iou"] == 0.0,
        rows[3]["bf"] is None and rows[3]["hd95"] is None,
        rows[7]["bf"] == 1.0 and rows[7]["hd95"] == 2.0,
        rows[9]["bf"] == 0.0 and abs(rows[9]["hd95"] - 5**.5) < 1e-10,
        len(_n5_contour(np.ones((3, 3), dtype=bool))) == 8,
    )
    if not all(checks):
        raise RuntimeError(f"N5 metric checks failed at {[i for i, ok in enumerate(checks) if not ok]}")
    return True
