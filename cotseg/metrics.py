"""Confusion metrics restricted to observed, annotated pixels (values in [0,1])."""
import numpy as np


def summarize(confusion):
    matrix = confusion.astype(np.float64)
    tp, truth, prediction = matrix.diagonal(), matrix.sum(1), matrix.sum(0)
    union, denominator = truth+prediction-tp, truth+prediction
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    f1 = np.divide(2*tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return {"mIoU": float(iou[union > 0].mean()) if (union > 0).any() else None,
            "mF1": float(f1[denominator > 0].mean()) if (denominator > 0).any() else None,
            "OA": float(tp.sum()/matrix.sum()) if matrix.sum() else None,
            "class_IoU": [float(x) if u else None for x, u in zip(iou, union)],
            "pixels": int(matrix.sum())}


class CoverageMetrics:
    def __init__(self, classes, modalities, ignore_index=255):
        self.classes, self.modalities, self.ignore = classes, modalities, ignore_index
        self.matrices = [np.zeros((classes, classes), np.int64) for _ in range(modalities+1)]

    def update(self, prediction, target, availability):
        count = np.asarray(availability, dtype=bool).sum(0)
        target, prediction = np.asarray(target), np.asarray(prediction)
        if target.shape != prediction.shape or target.shape != count.shape or target.ndim != 2:
            raise ValueError("Metrics require matching HW prediction/target and MHW availability")
        valid = (target != self.ignore) & (count > 0)
        if np.any((target[valid] < 0) | (target[valid] >= self.classes)) or np.any((prediction[valid] < 0) | (prediction[valid] >= self.classes)):
            raise ValueError("Invalid metric class ID")
        for region, matrix in enumerate(self.matrices):
            keep = valid if region == 0 else valid & (count == region)
            matrix += np.bincount(self.classes*target[keep]+prediction[keep], minlength=self.classes**2).reshape(self.classes, self.classes)

    def results(self):
        return {"overall": summarize(self.matrices[0]),
                "by_coverage": {f"n={n}": summarize(self.matrices[n]) for n in range(1, self.modalities+1)},
                "units": "fractions; undefined regions/classes are null"}
