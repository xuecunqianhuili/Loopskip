import torch


def masked_mse(pred, target, mask=None):
    error = (pred.float() - target.float()).square()
    if mask is None:
        return error.mean()
    mask = mask.expand_as(error)
    return (error * mask).sum() / mask.sum().clamp_min(1)


def deep_weights(mode="final_plus_mean"):
    if mode == "final_only":
        return (0., 0., 0., 1.)
    if mode == "final_plus_mean":
        return (1 / 3, 1 / 3, 1 / 3, 1.)
    if mode == "uniform":
        return (.5,) * 4
    if mode == "exponential":
        return tuple(2 * 2**i / 15 for i in range(4))
    raise ValueError(f"Unknown deep supervision weighting: {mode}")


def elastic_loss(exits, target, mask, skip_gear=None, skip_weight=1., distill_weight=.5, weighting="final_plus_mean"):
    metrics = {f"flow_g{g}": masked_mse(v, target, mask) for g, v in exits.items()}
    loss = sum(w * metrics[f"flow_g{g}"] for g, w in zip(range(3, 7), deep_weights(weighting)))
    if skip_gear is not None:
        distill = masked_mse(exits[skip_gear], exits[6].detach(), mask)
        loss = loss + skip_weight * ((1 - distill_weight) * metrics[f"flow_g{skip_gear}"] + distill_weight * distill)
        metrics["distill"] = distill
    metrics["loss"] = loss
    return loss, {k: v.detach() for k, v in metrics.items()}

