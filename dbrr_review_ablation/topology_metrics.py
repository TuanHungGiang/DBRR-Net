"""Native-resolution centerline and connected-component pair metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree


def different_component_pairs(
    source_labels: np.ndarray, matched_labels: np.ndarray
) -> tuple[int, int]:
    """Count matched pairs that share a source component but split in the match."""
    if len(source_labels) < 2:
        return 0, 0
    _, same_source = np.unique(source_labels, return_counts=True)
    _, same_both = np.unique(
        np.column_stack((source_labels, matched_labels)), axis=0, return_counts=True
    )
    pairs = int(np.sum(same_source * (same_source - 1) // 2, dtype=np.int64))
    intact = int(np.sum(same_both * (same_both - 1) // 2, dtype=np.int64))
    return pairs - intact, pairs


def match_direction(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    source_labels: np.ndarray,
    target_labels: np.ndarray,
    tolerance_px: float,
) -> tuple[int, int, int]:
    if not len(source_xy) or not len(target_xy):
        return 0, 0, 0
    distance, nearest = cKDTree(target_xy).query(source_xy)
    valid = distance <= tolerance_px
    different, total = different_component_pairs(
        source_labels[valid], target_labels[nearest[valid]]
    )
    return int(valid.sum()), different, total


def score_topology(
    probabilities: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    threshold: float,
    tolerance_px: float,
) -> dict[str, int | float | None]:
    from skimage.morphology import skeletonize

    matched_pred, matched_true, n_pred, n_true = 0, 0, 0, 0
    split_pairs, split_total, merge_pairs, merge_total = 0, 0, 0, 0
    connectivity = np.ones((3, 3), dtype=bool)
    for probability, target in zip(probabilities, targets, strict=True):
        if probability.ndim != 2 or probability.shape != target.shape:
            raise ValueError("Topology expects corresponding 2D native-resolution maps")
        pred = skeletonize(probability >= threshold)
        true = skeletonize(np.asarray(target, dtype=bool))
        pred_xy = np.argwhere(pred)
        true_xy = np.argwhere(true)
        pred_labels = label(pred, structure=connectivity)[0][pred]
        true_labels = label(true, structure=connectivity)[0][true]

        matched, different, total = match_direction(
            true_xy, pred_xy, true_labels, pred_labels, tolerance_px
        )
        matched_true += matched
        split_pairs += different
        split_total += total
        matched, different, total = match_direction(
            pred_xy, true_xy, pred_labels, true_labels, tolerance_px
        )
        matched_pred += matched
        merge_pairs += different
        merge_total += total
        n_pred += len(pred_xy)
        n_true += len(true_xy)

    precision = matched_pred / max(n_pred, 1)
    recall = matched_true / max(n_true, 1)
    return {
        "centerline_precision": precision,
        "centerline_recall": recall,
        "centerline_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "split_pair_rate": split_pairs / split_total if split_total else None,
        "split_pairs_evaluated": split_total,
        "merge_pair_rate": merge_pairs / merge_total if merge_total else None,
        "merge_pairs_evaluated": merge_total,
    }
