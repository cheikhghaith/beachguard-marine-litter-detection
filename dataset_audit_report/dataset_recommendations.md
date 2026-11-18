# Beach-Litter-Detection dataset audit recommendations

## Scope and method
- Audited local YOLO image/label files in `data/{train,valid,test}`; 1500 images and 1500 label files were inventoried.
- No project data or settings were modified. The reports are newly generated in this folder.
- Boundary checks use normalized YOLO coordinates converted to decoded image pixels. A box is "touching" within 0.0001 px; excursions beyond that tolerance "exceed."
- Very small boxes (<6px on the shorter side) and different-class box pairs with IoU >= 0.50 are heuristic review candidates, not automatic proof of bad annotations.
- Near duplicates are review candidates from 64-bit perceptual hashes with Hamming distance <= 6; they require visual confirmation.

## Split and class distribution

| Split | Images | Instances | bottle | can | plastic_bag | plastic_container | styrofoam | carton | other_litter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1050 | 3215 | 503 | 192 | 578 | 53 | 88 | 182 | 1619 |
| valid | 300 | 1048 | 154 | 62 | 217 | 13 | 17 | 47 | 538 |
| test | 150 | 521 | 71 | 19 | 82 | 6 | 7 | 22 | 314 |

The `other_litter` category dominates and is semantically broad. Plastic containers and styrofoam have the fewest training instances; cans and cartons are also below the 300-instance pilot target. Rare-class scores/counts should be interpreted cautiously, especially where validation/test support is very small.

## Rare-class collection targets

A practical first milestone is **300 verified training instances per class** for classes currently below that level. This is a staged balancing target, not a guarantee of accuracy or a universal minimum. The stretch column shows how many instances would be needed to reach 500. Prefer new, diverse, correctly labeled objects/scenes; do not count repeated copies or oversampled duplicates as new evidence.

| Class | Current train instances | Add to reach 300 | Add to reach 500 |
|---|---:|---:|---:|
| bottle | 503 | 0 | 0 |
| can | 192 | 108 | 308 |
| plastic_bag | 578 | 0 | 0 |
| plastic_container | 53 | 247 | 447 |
| styrofoam | 88 | 212 | 412 |
| carton | 182 | 118 | 318 |
| other_litter | 1619 | 0 | 0 |

If collection capacity is limited, prioritize plastic containers (+247 to 300), styrofoam (+212), carton (+118), then cans (+108). Bottle already has 503 training instances and plastic bag 578. These additions are counted in object instances, not images; the number of images needed depends on how many distinct items each image contains.

## Findings to resolve before retraining

- **Label/image pairing:** 0 images without labels; 0 orphan labels.
- **No-object labels:** 0 images have no valid object rows (per split: train=0, valid=0, test=0). The dataset converter also excludes source images without annotations, so clean-background images would not pass through its current filtering. If clean scenes occur in deployment, include them deliberately with empty labels in a future dataset-preparation workflow.
- **Box edges:** 31 boxes exceed image bounds; 37 touch an edge. Verify edge-truncated objects and annotation conventions; boxes slightly exceeding bounds may reflect rounding, but should be reviewed.
- **Potentially ambiguous geometry:** 15 different-class high-IoU box-pair flags; 155 very-small-box flags. Use `annotation_issues.csv` to review the images/lines, not as automatic rejection decisions.
- **Image decodes:** 0 images could not be decoded by OpenCV.
- **Duplicate/leakage checks:** 0 exact duplicate pairs; 0 exact cross-split pairs; 4 perceptual near-duplicate candidates, including 2 across splits. Visual review confirmed one cross-split pair is the same scene/frame with matching class-0 labels; the other is a closely related scene with matching class-0 boxes and should be checked against source provenance. See `duplicate_images.csv` and `split_leakage_report.txt`.

## Unknown source categories and `other_litter`

`prepare_local_dataset.py` maps names/supercategories containing bottle, can, bag/wrapper, container, styrofoam, or carton into IDs 0-5, in that order. Every remaining COCO category is assigned ID 6 (`other_litter`). Thus unrelated/unmatched categories can be silently absorbed into a broad class, and the same class may combine visually diverse objects. The converter's default original annotation source path was not available during this audit, so the exact raw category names/counts that became `other_litter` cannot be enumerated from the converted YOLO labels alone. Obtain the original annotation metadata locally and review the mapping before changing it; do not infer raw category identities from class 6 labels.

## Priority corrections

1. Manually resolve high-IoU cross-class overlaps, edge excursions, malformed rows, and suspicious small boxes listed in `annotation_issues.csv`.
2. Review the raw-category-to-`other_litter` mapping; split that catch-all into defensible classes only where annotation consistency and enough examples support it.
3. Collect diverse additional examples for rare classes toward the 300-instance pilot targets; audit labels as they are added.
4. Review exact and near-duplicate cross-split pairs. Keep all views of the same scene/source together in one split to prevent leakage.
5. Add accurately empty-label background images only when representative of expected use; avoid treating unlabeled litter as background.
6. Preserve the test split during dataset iteration and perform any rebalancing/splitting at the source-image or scene level, then validate counts and annotations again.

## Files

- `class_distribution.csv`: per-class instances and image coverage in each split.
- `annotation_issues.csv`: per-file and per-box anomalies/review candidates.
- `duplicate_images.csv`: exact duplicates and perceptual near-duplicate candidates.
- `split_leakage_report.txt`: concise cross-split summary and method.
- `original_files_verification.txt`: before/after content-hash verification of original project files.
