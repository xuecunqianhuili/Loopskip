import torch

from loopskip.upstream import deep_supervision_weights


def masked_mse(prediction, target, mask):
    error = (prediction.float() - target.float()).square() * mask
    return (error.sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).mean()


def objective(outputs, target, mask, skip, weighting="final_plus_mean", skip_weight=0.5, distill_weight=0.5):
    errors = {gear: masked_mse(value, target, mask) for gear, value in outputs.items()}
    if len(outputs) == 1:
        return next(iter(errors.values())), errors
    weights = deep_supervision_weights(4, weighting)
    loss = sum(errors[gear] * weight for gear, weight in enumerate(weights, 3))
    if skip in outputs:
        distill = masked_mse(outputs[skip], outputs[6].detach(), mask)
        loss = loss + skip_weight * ((1.0 - distill_weight) * errors[skip] + distill_weight * distill)
        errors["distill"] = distill
    return loss, errors
