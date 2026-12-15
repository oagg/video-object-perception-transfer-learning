# Third-party code, models and data

`src/cv_pipeline/vendor/lvvis.py` and `ytvoseval.py` are from:

https://github.com/haochenheheda/LVVIS/tree/cc3cdf4fea04c4b70baf67f472d88aee7156eb86/ov2seg/data_video/datasets/ytvis_api

Their upstream headers retain attribution to Facebook, Bowen Cheng, the YouTube-VOS COCO API and the COCO authors. The only compatibility modification in `ytvoseval.py` replaces two `dtype=np.float` occurrences with `dtype=np.float64`. Evaluation formulas and matching are not rewritten. See `src/cv_pipeline/vendor/PROVENANCE.json` for hashes.

The COCO-derived source states the Simplified BSD license; the original COCO license is included in `src/cv_pipeline/vendor/COCO_LICENSE.txt`. Preserve all upstream notices when redistributing. Repository-level licensing of the LV-VIS modifications should be reviewed before publishing under any additional license; no new license is granted over third-party work here.

SAM 2 is installed from its upstream repository at a fixed commit. Its code/model licenses and attribution remain upstream: https://github.com/facebookresearch/sam2 . Grounding DINO and CLIP have their own model/code terms.

LV-VIS data are released for non-commercial research under CC BY-NC-SA 4.0 according to the dataset repository. The full downloaded videos, annotations and checkpoints are excluded from Git. A short, attributed research demonstration and predicted masks from validation video 606 are included; see docs/ASSET_ATTRIBUTION.md for their source, transformations and CC BY-NC-SA 4.0 attribution. Do not redistribute them merely because they can be downloaded by the setup scripts.

Original author-owned project code is licensed under MIT (see LICENSE). This does not grant an MIT license over third-party evaluator code, datasets, model weights or derived media. Preserve all upstream notices; the LV-VIS repository code and its dataset have different licensing scopes.
