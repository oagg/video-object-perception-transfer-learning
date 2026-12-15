"""Generate descriptive evidence from immutable lightweight snapshots; CPU only."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evidence_statistics import ap_summary

VARIANTS = ("dino", "clip_context", "clip_masked", "clip_adapted")
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise FileExistsError(
            f"Preserve existing evidence; choose a new version: {path}"
        )
    path.write_text(text)


def latex_escape(text):
    return (
        str(text)
        .replace("_", r"\_\allowbreak ")
        .replace("&", r"\&")
        .replace("%", r"\%")
    )


def main():
    observed = ROOT / "results/observed"
    source = observed / "final_category_metrics.csv"
    rows = list(csv.DictReader(source.open()))
    source_ref = {"path": str(source.relative_to(ROOT)), "sha256": digest(source)}
    summary_path = observed / "final_summary.json"
    final = json.loads(summary_path.read_text())
    weighted = {
        "schema_version": 1,
        "analysis": "post_hoc_descriptive_no_model_or_evaluator_execution",
        "source": source_ref,
        "definition": "sum(category_AP * annotated_instances) / sum(annotated_instances), evaluable categories only; not pooled AP",
        "null_policy": "Exclude missing category AP from numerator and denominator; never replace with zero",
        "splits": {},
    }
    support = {}
    output_rows = []
    for split in ("dev", "holdout"):
        selected = sorted(
            [r for r in rows if r["split"] == split],
            key=lambda r: (-int(r["instances"]), int(r["id"])),
        )
        weighted["splits"][split] = {}
        for variant in VARIANTS:
            result = ap_summary(selected, variant)
            if not np.isclose(
                result["macro_ap"],
                final["splits"][split]["variants"][variant]["AP"],
                atol=1e-12,
                rtol=0,
            ):
                raise ValueError("CSV macro AP contradicts final snapshot")
            weighted["splits"][split][variant] = result
        pairs = [
            r for r in selected if r["dino_AP"] != "" and r["clip_adapted_AP"] != ""
        ]
        delta = [float(r["clip_adapted_AP"]) - float(r["dino_AP"]) for r in pairs]
        weighted["splits"][split]["paired_categories"] = {
            "count": len(pairs),
            "wins": sum(d > 1e-12 for d in delta),
            "losses": sum(d < -1e-12 for d in delta),
            "ties": sum(abs(d) <= 1e-12 for d in delta),
        }
        reserved = [r for r in selected if r["reserved"].lower() == "true"]
        support[split] = {
            "instances": sum(int(r["instances"]) for r in selected),
            "median_category_instances": float(
                np.median([int(r["instances"]) for r in selected])
            ),
            "categories_at_most_10_instances": sum(
                int(r["instances"]) <= 10 for r in selected
            ),
            "reserved_instances": sum(int(r["instances"]) for r in reserved),
            "reserved_categories": [
                {
                    k: int(r[k]) if k in ("id", "instances", "videos") else r[k]
                    for k in ("id", "name", "instances", "videos")
                }
                for r in reserved
            ],
            "reserved_AP": {
                v: final["splits"][split]["variants"][v]["reserved_AP"]
                for v in VARIANTS
            },
            "scope": "Reserved from labeled adaptation; pretraining exposure unknown. Per-class video counts overlap and must not be summed as unique videos.",
        }
        for r in selected:
            output_rows.append(
                dict(
                    r,
                    delta_clip_adapted_minus_dino=(
                        float(r["clip_adapted_AP"]) - float(r["dino_AP"])
                    )
                    if r["dino_AP"] and r["clip_adapted_AP"]
                    else "",
                )
            )
    save(observed / "weighted_ap.json", weighted)
    save(observed / "reserved_support.json", {"source": source_ref, "splits": support})
    with (observed / "category_comparison_v1.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    texdir = ROOT / "docs/informe/tables"
    texdir.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "holdout"):
        selected = [r for r in output_rows if r["split"] == split]
        lines = []
        for offset in range(0, len(selected), 34):
            lines += [
                r"\begin{table*}[p]\centering\small\setlength{\tabcolsep}{3pt}",
                r"\caption{Recorded "
                + split
                + r" category AP (percent), ordered by support. R: reserved. --: undefined AP. Part "
                + str(offset // 34 + 1)
                + r".}",
                r"\begin{tabular}{r p{3.8cm} c r r r r r r r}",
                r"\toprule ID & Category & R & Inst. & Vid. & DINO & Context & Masked & Adapted & Delta pp \\ \midrule",
            ]
            for r in selected[offset : offset + 34]:
                vals = [
                    str(r["id"]),
                    latex_escape(r["name"]),
                    "Y" if r["reserved"].lower() == "true" else "N",
                    r["instances"],
                    r["videos"],
                ]
                vals += [
                    f"{100 * float(r[v + '_AP']):.2f}" if r[v + "_AP"] != "" else "--"
                    for v in VARIANTS
                ]
                d = r["delta_clip_adapted_minus_dino"]
                vals += [f"{100 * d:+.2f}" if d != "" else "--"]
                lines.append(" & ".join(vals) + r" \\")
            lines += [r"\bottomrule\end{tabular}\end{table*}\clearpage"]
        (texdir / f"categories_{split}.tex").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, constrained_layout=True
    )
    for ax, split in zip(axes, ("dev", "holdout")):
        for flag, color, marker, label in (
            (False, "#194e78", "o", "Base"),
            (True, "#bf5b17", "^", "Reserved"),
        ):
            rs = [
                r
                for r in output_rows
                if r["split"] == split
                and (r["reserved"].lower() == "true") == flag
                and r["delta_clip_adapted_minus_dino"] != ""
            ]
            ax.scatter(
                [int(r["instances"]) for r in rs],
                [100 * r["delta_clip_adapted_minus_dino"] for r in rs],
                c=color,
                marker=marker,
                label=label,
                alpha=0.7,
                s=28,
            )
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xscale="log", xlabel="Annotated trajectories per category", title=split)
        ax.grid(alpha=0.15)
        ax.legend(frameon=False)
    axes[0].set_ylabel("AP adapted minus DINO (percentage points)")
    fig.savefig(ROOT / "docs/assets/ap_delta_support_v1.png", dpi=200)
    plt.close(fig)
    save(
        observed / "ap_uncertainty_status.json",
        {
            "status": "not_available_without_recomputing_split_AP",
            "source": source_ref,
            "requested_replicates": 2000,
            "seed": 42,
            "intervals": None,
            "reason": "Lightweight snapshots contain aggregate category AP and matches, not all GT/prediction masks or sufficient evaluator state. Aggregate AP cannot be recovered by averaging per-video AP. Holdout metric recomputation is prohibited in this revision.",
            "implemented_helper": "scripts/evidence_statistics.py:paired_video_bootstrap; fixture-tested, not run on experiment data",
            "interpretation": "No claim that the effect is significant OR indistinguishable from noise is supported by an unavailable interval. One training seed; dev checkpoint selection; scene independence unverified.",
        },
    )
    audit_path = ROOT / "results/exploratory/dev_confidence_v1/audit.json"
    audit = json.loads(audit_path.read_text())
    save(
        observed / "unmatched_diagnostics_v1.json",
        {
            "sources": [
                source_ref,
                {
                    "path": str(audit_path.relative_to(ROOT)),
                    "sha256": digest(audit_path),
                },
                {
                    "path": str(summary_path.relative_to(ROOT)),
                    "sha256": digest(summary_path),
                },
            ],
            "dev_classification_groups": audit["classification_groups"],
            "dev_localization": audit["localization"],
            "holdout_unmatched_predictions": final["splits"]["holdout"]["variants"][
                "dino"
            ]["unmatched_predictions"],
            "unmatched_by_category": None,
            "unmatched_confidence_histogram": None,
            "reason": "The lightweight audit has group medians only. No record-level category/confidence mapping for unmatched predictions was transferred. Do not infer histograms from medians or confusion matrices of matched tracks.",
            "scope": "No geometric match does not prove an object is absent; filtered vocabulary and annotations limit interpretation.",
        },
    )
    paired_path = observed / "sam_paired.json"
    paired = json.loads(paired_path.read_text())
    fig, ax = plt.subplots(figsize=(8, 2.6), constrained_layout=True)
    for y, key, label in (
        (1, "oracle", "Oracle GT boxes"),
        (0, "perturbed", "Synthetic jitter (same training family)"),
    ):
        item = paired[key]
        low, high = item["video_cluster_bootstrap_95_percentile"]
        mean = item["mean_iou_delta"]
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            capsize=5,
            color="#194e78",
            label="Mean and 95% video-cluster interval" if y else None,
        )
        ax.scatter(
            [item["median_iou_delta"]],
            [y],
            marker="D",
            facecolor="white",
            edgecolor="#bf5b17",
            s=45,
            zorder=5,
            label="Median sample change" if y else None,
        )
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks([1, 0], ["Oracle GT boxes", "Synthetic jitter"])
    ax.set(xlabel="Adapted minus original IoU (absolute)", ylim=(-0.5, 1.55))
    ax.set_title(
        "SAM paired dev uncertainty; NOT global video AP intervals", fontsize=11
    )
    ax.legend(loc="upper center", frameon=False, fontsize=8)
    fig.savefig(ROOT / "docs/assets/sam_uncertainty_context_v1.png", dpi=200)
    plt.close(fig)
    generated = [
        observed / n
        for n in (
            "weighted_ap.json",
            "reserved_support.json",
            "category_comparison_v1.csv",
            "ap_uncertainty_status.json",
            "unmatched_diagnostics_v1.json",
        )
    ]
    generated += [ROOT / "docs/assets/sam_uncertainty_context_v1.png"]
    generated += list(texdir.glob("categories_*.tex")) + [
        ROOT / "docs/assets/ap_delta_support_v1.png"
    ]
    save(
        observed / "analysis_provenance_v1.json",
        {
            "inputs": [
                source_ref,
                {
                    "path": str(summary_path.relative_to(ROOT)),
                    "sha256": digest(summary_path),
                },
                {
                    "path": str(audit_path.relative_to(ROOT)),
                    "sha256": digest(audit_path),
                },
            ],
            "tools": [
                {"path": str(p.relative_to(ROOT)), "sha256": digest(p)}
                for p in (Path(__file__), ROOT / "scripts/evidence_statistics.py")
            ],
            "outputs": [
                {"path": str(p.relative_to(ROOT)), "sha256": digest(p)}
                for p in generated
            ],
            "new_model_runs": 0,
            "holdout_evaluator_runs": 0,
        },
    )
    print(json.dumps(weighted, indent=2))


if __name__ == "__main__":
    main()
