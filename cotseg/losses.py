"""Segmentation, anchor, modality and stop-gradient source-reliability objectives."""
import torch
from torch.nn import functional as F
from .model import masked_softmax


def masked_ce(logits, labels, valid):
    if not valid.any():
        return logits.sum() * 0.
    return F.cross_entropy(logits.permute(0, 2, 3, 1)[valid], labels[valid])


def cotseg_loss(output, target, ignore_index=255, lambda_anchor=.1,
                lambda_modality=.1, lambda_reliability=.1):
    logits = output["logits"]
    classes = logits.shape[1]
    annotated = target != ignore_index
    if ((target[annotated] < 0) | (target[annotated] >= classes)).any():
        raise ValueError("Labels must be indexed 0..K-1, or ignore_index")
    valid = output["observed"] & annotated
    ce = masked_ce(logits, target, valid)
    if valid.any():
        probability = logits.softmax(1) * valid[:, None]
        onehot = F.one_hot(target.masked_fill(~valid, 0), classes).permute(0, 3, 1, 2) * valid[:, None]
        intersection = (probability * onehot).sum((0, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) /
                    (probability.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1e-6)).mean()
    else:
        dice = logits.sum() * 0.
    aux = output["aux"]
    size = aux["weights"].shape[-2:]
    labels = F.interpolate(target[:, None].float(), size=size, mode="nearest")[:, 0].long()
    supervised = (labels != ignore_index) & aux["masks"].any(1)
    overlap = aux["masks"].sum(1) >= 2
    anchor = masked_ce(aux["anchor_logits"], labels, supervised & overlap)
    per_modality = [masked_ce(scores, labels, supervised & mask)
                    for scores, mask in zip(aux["semantic_logits"].unbind(1), aux["masks"].unbind(1))
                    if (supervised & mask).any()]
    modality = torch.stack(per_modality).mean() if per_modality else aux["semantic_logits"].sum() * 0.
    if supervised.any():
        log_probabilities = aux["source_logits"].log_softmax(2)
        indices = labels.masked_fill(~supervised, 0)[:, None, None].expand(-1, log_probabilities.shape[1], 1, -1, -1)
        correct = log_probabilities.gather(2, indices).squeeze(2)
        # Targets are probabilities, not source losses; gradients stop here.
        teacher = masked_softmax(correct, aux["admissible"], 1).detach()
        kl = teacher * (teacher.clamp_min(1e-8).log() - aux["weights"].clamp_min(1e-8).log())
        reliability = kl.sum(1)[supervised].mean()
    else:
        reliability = aux["weights"].sum() * 0.
    total = ce + dice + lambda_anchor * anchor + lambda_modality * modality + lambda_reliability * reliability
    parts = dict(ce=ce, dice=dice, anchor=anchor, modality=modality, reliability=reliability)
    return total, {key: float(value.detach()) for key, value in parts.items()}
