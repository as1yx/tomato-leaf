import math

import settings


def measure_counts(leaf_px, green_px, glare_px, edge_px, area):
    if leaf_px < settings.MIN_LEAF_PX:
        return "too_small", None
    if leaf_px > settings.MAX_LEAF_FRACTION * area:
        return "overfull", None
    if green_px > leaf_px or glare_px > leaf_px:
        return "segmentation_invalid", None
    if edge_px >= settings.MIN_EDGE_PX:
        return "touches_edge", None
    if glare_px >= settings.MAX_GLARE_FRACTION * leaf_px:
        return "glare", None
    return "ok", 100.0 * green_px / leaf_px


def health_result(outputs, threshold, output_type="logits"):
    if len(outputs) != 2:
        raise ValueError("expected two outputs")
    healthy, unhealthy = float(outputs[0]), float(outputs[1])
    if not math.isfinite(healthy) or not math.isfinite(unhealthy):
        raise ValueError("non-finite model output")
    if output_type == "logits":
        peak = max(healthy, unhealthy)
        healthy, unhealthy = math.exp(healthy - peak), math.exp(unhealthy - peak)
        unhealthy /= healthy + unhealthy
    elif output_type != "probabilities" or not (
        0 <= healthy <= 1 and 0 <= unhealthy <= 1 and abs(healthy + unhealthy - 1) < 0.01
    ):
        raise ValueError("invalid model output type or probability pair")
    return {
        "label": int(unhealthy >= threshold),
        "score_unhealthy": unhealthy,
        "status": "ok",
    }


def detect_wilting(image):
    return None


def detect_pest(image):
    return None
