# Follow-up protocol

This analysis responds to the observed failure on unfamiliar mixtures. The primary experiment in PROTOCOL.md remains frozen. All training and model comparisons in this follow-up use development maps or a separate source. The 7,378-map final partition is excluded throughout the follow-up.

## Mechanism and controlled comparisons

Long scratches can cross several wafer regions while a center or edge pattern occupies part of the same map. We test two changes. The first fits independent binary forests for each defect. The second adds directional features that measure failure density and sustained failures along narrow strips. Cross both choices in a 2 × 2 design. Use the original 102 features as the reference. Each forest uses 200 trees, seed 8811, a minimum leaf size of one, and the 0.5 label threshold. Independent detectors have more total trees, so record fitting cost.

Generate directional features from the image alone. At 12 evenly spaced orientations, group dies in strips 1.5 pixels wide. Compute peak failure density on strips with at least 20 dies, peak minimum density across three longitudinal segments with at least four tested dies each, and the fraction of eligible strips with failure density above 0.4. This adds 36 features. No training augmentation or post-hoc threshold selection is used.

Reuse the documented development comparison's training and assessment row identifiers. Remove every four-defect mixture from training. Report complete-label accuracy on four-defect assessment maps as the main mechanism endpoint, Scratch recall, performance on other mixtures, and counts by mixture. Show a paired image-bootstrap interval conditional on those four mixtures. The assessment set was explored earlier, so interpreting this experiment requires the separate transfer benchmark.

## External transfer

Use the publicly released course WM-811K development subset, with no fitting or threshold selection on it. It is a different source and was previously used in course homework. Keep the supplied die states and resample the 64 × 64 maps to 52 × 52 by nearest-neighbor center sampling. Remove matches to MixedWM38 training inputs and group exact rotation/reflection duplicates after resizing. Exclude conflicting reference labels. Link lots that share duplicates for paired cluster-bootstrap uncertainty. Report agreement with the single annotated pattern, top-ranked pattern on annotated defective wafers, recall of the annotated pattern and the fraction of normal maps flagged. Single-pattern annotations limit interpretation of additional predictions.

Report all four methods, all four withheld mixtures and both datasets. Keep the deployed model tied to the original held-out study. Follow-up findings can motivate a future prospective validation.

## Supplemental capacity control

The initial four-way comparison suggested a gain for separate detectors. Before fitting a supplementary control, fix 25 trees per independent label, giving 200 trees in total, the same count as the joint baseline. Reuse its 102 features, training rows, seed and decision threshold. Report the same two benchmarks. This diagnostic addresses total tree count. Training objectives and split costs still differ. It is an exploratory addition made after inspecting the four-way comparison.
