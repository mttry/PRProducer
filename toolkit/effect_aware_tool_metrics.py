from __future__ import annotations

import copy
from typing import Any


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile_value / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    upper_weight = rank - lower
    return ordered[lower] * (1.0 - upper_weight) + ordered[upper] * upper_weight


def _family_raw() -> dict[str, Any]:
    return {
        "gtCount": 0,
        "predCount": 0,
        "matchedCount": 0,
        "numericAbsErrorSum": 0.0,
        "numericAbsErrorCount": 0,
        "numericRelErrorSum": 0.0,
        "numericRelErrorCount": 0,
        "pointL2ErrorSum": 0.0,
        "pointL2ErrorCount": 0,
        "colorChannelAbsErrorSum": 0.0,
        "colorChannelAbsErrorCount": 0,
        "boolCorrectCount": 0,
        "boolComparableCount": 0,
        "enumCorrectCount": 0,
        "enumComparableCount": 0,
        "keyframeCountAbsErrorSum": 0.0,
        "keyframeCountAbsErrorCount": 0,
        "keyframeTimeAbsErrorSum": 0.0,
        "keyframeTimeAbsErrorCount": 0,
        "keyframeValueAbsErrorSum": 0.0,
        "keyframeValueAbsErrorCount": 0,
    }


def empty_effect_aware_raw() -> dict[str, Any]:
    create_clip = _family_raw()
    create_clip.update(
        {
            "assetCorrectCount": 0,
            "sequenceCorrectCount": 0,
            "trackTypeCorrectCount": 0,
            "trackIndexExactCount": 0,
            "trackIndexAbsErrorSum": 0.0,
            "trackIndexAbsErrorCount": 0,
            "startTimeAbsErrorSum": 0.0,
            "startTimeAbsErrorCount": 0,
            "timelineIoUSum": 0.0,
            "timelineIoUCount": 0,
            "sourceInAbsErrorSum": 0.0,
            "sourceInAbsErrorCount": 0,
            "sourceOutAbsErrorSum": 0.0,
            "sourceOutAbsErrorCount": 0,
            "sourceRangeIoUSum": 0.0,
            "sourceRangeIoUCount": 0,
            "audioLinkCorrectCount": 0,
            "audioLinkComparableCount": 0,
        }
    )

    clip_motion = _family_raw()
    clip_motion.update(
        {
            "positionL2ErrorSum": 0.0,
            "positionL2ErrorCount": 0,
            "scaleAbsErrorSum": 0.0,
            "scaleAbsErrorCount": 0,
            "scaleWidthAbsErrorSum": 0.0,
            "scaleWidthAbsErrorCount": 0,
            "rotationAbsErrorSum": 0.0,
            "rotationAbsErrorCount": 0,
            "anchorPointL2ErrorSum": 0.0,
            "anchorPointL2ErrorCount": 0,
            "uniformScaleCorrectCount": 0,
            "uniformScaleComparableCount": 0,
            "cropEdgeAbsErrorSum": 0.0,
            "cropEdgeAbsErrorCount": 0,
        }
    )

    clip_opacity = _family_raw()
    clip_opacity.update(
        {
            "opacityAbsErrorSum": 0.0,
            "opacityAbsErrorCount": 0,
            "blendModeCorrectCount": 0,
            "blendModeComparableCount": 0,
        }
    )

    return {
        "createClip": create_clip,
        "clipMotion": clip_motion,
        "clipOpacity": clip_opacity,
        "ensureEffect": _family_raw(),
        "applyEffect": _family_raw(),
        "effectParam": {**_family_raw(), "numericComparisons": []},
        "effectParamKeyframes": _family_raw(),
    }


def merge_effect_aware_raw(destination: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict):
            target = destination.setdefault(key, {})
            merge_effect_aware_raw(target, value)
        elif isinstance(value, list):
            destination.setdefault(key, []).extend(copy.deepcopy(value))
        elif isinstance(value, (int, float)):
            destination[key] = destination.get(key, 0) + value
        else:
            destination[key] = copy.deepcopy(value)
    return destination


def _finalize_effect_param_value_quality(raw: dict[str, Any], tool_f1: float) -> dict[str, Any]:
    comparisons = [item for item in raw.get("numericComparisons", []) if isinstance(item, dict)]
    gt_values_by_key: dict[str, list[float]] = {}
    for item in comparisons:
        key = str(item.get("key") or "")
        gt_value = item.get("gt")
        if isinstance(gt_value, bool) or not isinstance(gt_value, (int, float)):
            continue
        gt_values_by_key.setdefault(key, []).append(float(gt_value))

    ranges = {
        key: max(values) - min(values)
        for key, values in gt_values_by_key.items()
        if values
    }

    normalized_errors: list[float] = []
    zero_error_count = 0
    zero_count = 0
    for item in comparisons:
        key = str(item.get("key") or "")
        gt_value = item.get("gt")
        abs_error = item.get("absError")
        if (
            isinstance(gt_value, bool)
            or isinstance(abs_error, bool)
            or not isinstance(gt_value, (int, float))
            or not isinstance(abs_error, (int, float))
        ):
            continue
        error = float(abs_error)
        if float(gt_value) == 0.0:
            zero_count += 1
            zero_error_count += int(error <= 1.0)
        value_range = float(ranges.get(key, 0.0))
        if value_range > 0.0:
            normalized_errors.append(error / value_range)

    tolerance_accuracy = safe_div(
        float(sum(error <= 0.05 for error in normalized_errors)),
        float(len(normalized_errors)),
    )
    return {
        "normalizedMAE": safe_div(float(sum(normalized_errors)), float(len(normalized_errors))),
        "normalizedMedianError": percentile(normalized_errors, 50.0),
        "normalizedP90Error": percentile(normalized_errors, 90.0),
        "normalizedToleranceAccuracyAt5Pct": tolerance_accuracy,
        "normalizedErrorCount": len(normalized_errors),
        "numericComparisonCount": len(comparisons),
        "zeroAccuracyAbsLe1": safe_div(float(zero_error_count), float(zero_count)),
        "zeroComparableCount": zero_count,
        "toolF1TimesNormalizedToleranceAccuracyAt5Pct": tool_f1 * tolerance_accuracy,
    }


def _finalize_family(raw: dict[str, Any]) -> dict[str, Any]:
    precision = safe_div(float(raw.get("matchedCount", 0)), float(raw.get("predCount", 0)))
    recall = safe_div(float(raw.get("matchedCount", 0)), float(raw.get("gtCount", 0)))
    return {
        **raw,
        "toolPrecision": precision,
        "toolRecall": recall,
        "toolF1": f1(precision, recall),
        "numericMAE": safe_div(float(raw.get("numericAbsErrorSum", 0.0)), float(raw.get("numericAbsErrorCount", 0))),
        "numericRelativeErrorMean": safe_div(
            float(raw.get("numericRelErrorSum", 0.0)),
            float(raw.get("numericRelErrorCount", 0)),
        ),
        "pointL2Mean": safe_div(float(raw.get("pointL2ErrorSum", 0.0)), float(raw.get("pointL2ErrorCount", 0))),
        "colorChannelMAE": safe_div(
            float(raw.get("colorChannelAbsErrorSum", 0.0)),
            float(raw.get("colorChannelAbsErrorCount", 0)),
        ),
        "boolAccuracy": safe_div(float(raw.get("boolCorrectCount", 0)), float(raw.get("boolComparableCount", 0))),
        "enumAccuracy": safe_div(float(raw.get("enumCorrectCount", 0)), float(raw.get("enumComparableCount", 0))),
        "keyframeCountMAE": safe_div(
            float(raw.get("keyframeCountAbsErrorSum", 0.0)),
            float(raw.get("keyframeCountAbsErrorCount", 0)),
        ),
        "keyframeTimeMAESeconds": safe_div(
            float(raw.get("keyframeTimeAbsErrorSum", 0.0)),
            float(raw.get("keyframeTimeAbsErrorCount", 0)),
        ),
        "keyframeValueMAE": safe_div(
            float(raw.get("keyframeValueAbsErrorSum", 0.0)),
            float(raw.get("keyframeValueAbsErrorCount", 0)),
        ),
    }


def finalize_effect_aware(raw: dict[str, Any]) -> dict[str, Any]:
    finalized = copy.deepcopy(raw)

    create_clip = _finalize_family(finalized["createClip"])
    create_clip.update(
        {
            "assetAccuracy": safe_div(
                float(create_clip.get("assetCorrectCount", 0)),
                float(create_clip.get("matchedCount", 0)),
            ),
            "sequenceAccuracy": safe_div(
                float(create_clip.get("sequenceCorrectCount", 0)),
                float(create_clip.get("matchedCount", 0)),
            ),
            "trackTypeAccuracy": safe_div(
                float(create_clip.get("trackTypeCorrectCount", 0)),
                float(create_clip.get("matchedCount", 0)),
            ),
            "trackIndexExactAccuracy": safe_div(
                float(create_clip.get("trackIndexExactCount", 0)),
                float(create_clip.get("matchedCount", 0)),
            ),
            "trackIndexMAE": safe_div(
                float(create_clip.get("trackIndexAbsErrorSum", 0.0)),
                float(create_clip.get("trackIndexAbsErrorCount", 0)),
            ),
            "startTimeMAESeconds": safe_div(
                float(create_clip.get("startTimeAbsErrorSum", 0.0)),
                float(create_clip.get("startTimeAbsErrorCount", 0)),
            ),
            "timelineIoUMean": safe_div(
                float(create_clip.get("timelineIoUSum", 0.0)),
                float(create_clip.get("timelineIoUCount", 0)),
            ),
            "sourceInMAESeconds": safe_div(
                float(create_clip.get("sourceInAbsErrorSum", 0.0)),
                float(create_clip.get("sourceInAbsErrorCount", 0)),
            ),
            "sourceOutMAESeconds": safe_div(
                float(create_clip.get("sourceOutAbsErrorSum", 0.0)),
                float(create_clip.get("sourceOutAbsErrorCount", 0)),
            ),
            "sourceRangeIoUMean": safe_div(
                float(create_clip.get("sourceRangeIoUSum", 0.0)),
                float(create_clip.get("sourceRangeIoUCount", 0)),
            ),
            "audioLinkingAccuracy": safe_div(
                float(create_clip.get("audioLinkCorrectCount", 0)),
                float(create_clip.get("audioLinkComparableCount", 0)),
            ),
        }
    )

    clip_motion = _finalize_family(finalized["clipMotion"])
    clip_motion.update(
        {
            "positionL2Mean": safe_div(
                float(clip_motion.get("positionL2ErrorSum", 0.0)),
                float(clip_motion.get("positionL2ErrorCount", 0)),
            ),
            "scaleAbsErrorMean": safe_div(
                float(clip_motion.get("scaleAbsErrorSum", 0.0)),
                float(clip_motion.get("scaleAbsErrorCount", 0)),
            ),
            "scaleWidthAbsErrorMean": safe_div(
                float(clip_motion.get("scaleWidthAbsErrorSum", 0.0)),
                float(clip_motion.get("scaleWidthAbsErrorCount", 0)),
            ),
            "rotationAbsErrorMean": safe_div(
                float(clip_motion.get("rotationAbsErrorSum", 0.0)),
                float(clip_motion.get("rotationAbsErrorCount", 0)),
            ),
            "anchorPointL2Mean": safe_div(
                float(clip_motion.get("anchorPointL2ErrorSum", 0.0)),
                float(clip_motion.get("anchorPointL2ErrorCount", 0)),
            ),
            "uniformScaleAccuracy": safe_div(
                float(clip_motion.get("uniformScaleCorrectCount", 0)),
                float(clip_motion.get("uniformScaleComparableCount", 0)),
            ),
            "cropEdgeMAE": safe_div(
                float(clip_motion.get("cropEdgeAbsErrorSum", 0.0)),
                float(clip_motion.get("cropEdgeAbsErrorCount", 0)),
            ),
        }
    )

    clip_opacity = _finalize_family(finalized["clipOpacity"])
    clip_opacity.update(
        {
            "opacityMAE": safe_div(
                float(clip_opacity.get("opacityAbsErrorSum", 0.0)),
                float(clip_opacity.get("opacityAbsErrorCount", 0)),
            ),
            "blendModeAccuracy": safe_div(
                float(clip_opacity.get("blendModeCorrectCount", 0)),
                float(clip_opacity.get("blendModeComparableCount", 0)),
            ),
        }
    )

    result = {
        "createClip": create_clip,
        "clipMotion": clip_motion,
        "clipOpacity": clip_opacity,
        "ensureEffect": _finalize_family(finalized["ensureEffect"]),
        "applyEffect": _finalize_family(finalized["applyEffect"]),
        "effectParam": _finalize_family(finalized["effectParam"]),
        "effectParamKeyframes": _finalize_family(finalized["effectParamKeyframes"]),
    }
    result["effectParam"].update(
        _finalize_effect_param_value_quality(
            finalized["effectParam"],
            float(result["effectParam"]["toolF1"]),
        )
    )
    result["otherEffectRepresentative"] = {
        "ensureToolF1": result["ensureEffect"]["toolF1"],
        "applyToolF1": result["applyEffect"]["toolF1"],
        "paramToolF1": result["effectParam"]["toolF1"],
        "paramNormalizedToleranceAccuracyAt5Pct": result["effectParam"][
            "normalizedToleranceAccuracyAt5Pct"
        ],
        "paramToolF1TimesNormalizedToleranceAccuracyAt5Pct": result["effectParam"][
            "toolF1TimesNormalizedToleranceAccuracyAt5Pct"
        ],
    }
    return result
