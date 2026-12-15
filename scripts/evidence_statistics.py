"""Post-hoc summaries of recorded category AP; never invokes an evaluator/model.

Kept outside frozen src/cv_pipeline so historical model-code hashes stay intact.
"""

import numpy as np


def ap_summary(rows, variant):
    """Macro and support-weighted mean of evaluable category AP (not pooled AP)."""
    values, weights = [], []
    for row in rows:
        ap = row.get(variant + "_AP")
        if ap is None or ap == "":
            continue
        ap, weight = float(ap), int(row["instances"])
        if not np.isfinite(ap) or not 0 <= ap <= 1 or weight <= 0:
            raise ValueError("Evaluable AP needs finite [0,1] and positive support")
        values.append(ap)
        weights.append(weight)
    return {
        "macro_ap": float(np.mean(values)) if values else None,
        "instance_weighted_category_ap": float(np.average(values, weights=weights))
        if values
        else None,
        "evaluable_categories": len(values),
        "evaluable_instances": sum(weights),
    }


def paired_video_bootstrap(video_ids, statistic, variants, replicates=2000, seed=42):
    """Percentile CI, recomputing a statistic on identical video draws per variant.

    statistic(draw) must return split-level AP for every variant, including
    duplicated clusters with fresh IDs. It MUST NOT average per-video AP.
    The callback owns GT/prediction duplication, category universe, maxDets and
    undefined-AP policy. No callback using model inference is needed or allowed.
    This helper is tested on fixtures only; production requires raw sufficient
    evidence and explicit authorization to recompute the metric.
    """
    ids = list(video_ids)
    if not ids or len(set(ids)) != len(ids) or replicates < 2:
        raise ValueError("Need unique videos and at least two replicates")
    if not {"clip_adapted", "dino"} <= set(variants):
        raise ValueError("Paired delta requires clip_adapted and dino")
    rng = np.random.default_rng(seed)
    samples = {v: [] for v in variants}
    deltas = []
    for _ in range(replicates):
        draw = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
        result = statistic(draw)
        for variant in variants:
            value = result[variant]
            if value is None or not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Undefined replicate: do not replace AP with zero")
            samples[variant].append(float(value))
        deltas.append(float(result["clip_adapted"] - result["dino"]))
    return {
        "replicates": replicates,
        "seed": seed,
        "unit": "video_cluster",
        "variant_95_percentile": {
            v: np.percentile(x, [2.5, 97.5]).tolist() for v, x in samples.items()
        },
        "paired_delta_95_percentile": np.percentile(deltas, [2.5, 97.5]).tolist(),
    }
