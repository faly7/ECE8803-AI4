# Additional real wafer lots and longer training

This extension tests whether additional production wafer maps improve transfer while preserving recognition of unfamiliar mixtures. It continues the existing two dataset families. The larger WM-811K archive contains 811,457 maps and 172,950 annotated maps. MixedWM38 includes measured and generated maps. The source archive is pinned to its public Git commit and verified file digests in expanded_data.py. A restricted data reader reconstructs numeric values without importing classes from the archive. All 25,956 course-subset labels, lots and converted 64 × 64 maps must match before the additional data is used.

## Data partition

Use the same 52 × 52 input conversion and two-channel, 2 × 2 averaged representation as the current CNN. Group maps that give exactly identical model inputs under square symmetries. Link WM-811K lots sharing such an input. Exclude conflicting-label groups and remove matches to any MixedWM38 representative. Exclude every linked lot component touching the previously inspected course subset. Retain one representative per remaining identical-input group.

Assign the retained linked groups with five-fold stratified group splitting, seed 8850. Fold 0 is the new test set, fold 1 is calibration, and folds 2–4 form the modeling pool. Apply another five-fold stratified group split to that pool with seed 8851. Its fold 0 is validation and its remaining folds are training. Record class and lot counts before training. The test set is scored only after all models and checkpoint selections are complete. Normal calibration maps set the external alarm cutoff. Test labels have no role in checkpoint or threshold selection.

Source training uses the same 15,614 MixedWM38 maps with at most three patterns. Source validation uses the original calibration partition after removing four-pattern rows and model-input matches to source training. Existing 651 four-pattern and 5,349 other development outcomes remain exploratory references. The original 7,378-row test is excluded from scoring in this extension.

## Matched comparisons

Use the existing spatial CNN with 31,304 parameters, CPU AdamW, learning rate 0.002, weight decay 0.0001 and batch size 128. Fit seeds 8811–8815. No new input augmentation, architectural search or external pretrained weights.

1. Original baseline. Ten epochs on the original source maps, reproducing the existing spatial-CNN procedure.
2. Longer source training. Up to 50 epochs on source data only, with two independently shuffled source passes per epoch.
3. Additional data, full labels. Up to 50 epochs with equal source and WM-811K sampling. Convert each named WM-811K annotation to one positive label and seven negative labels.
4. Additional data, observed labels. Use the same maps, initialization, batches and budget as the full-label arm. For named WM-811K annotations, include only the named positive in the loss. For normal annotations, include all eight negatives. Source maps retain their complete labels.

Each expanded-data epoch includes every source training row once and the same number of sampled WM-811K training rows. Half of the additional draws are normal. The other half samples the eight named categories uniformly, then samples a map within that category. Source-only longer training has the same number of optimization examples per epoch.

For arms 2–4, select the checkpoint minimizing a common validation loss: the equal-weight mean of source full-label BCE, target normal BCE, and target observed-positive BCE. Compute each group mean separately. Stop after eight epochs without improvement, after at least ten epochs, with a maximum of 50. The original baseline uses its tenth epoch. The common criterion uses only the declared validation partitions. Record every epoch, selection and training time. This partial-label loss follows established ideas, including Durand et al. (CVPR 2019, https://openaccess.thecvf.com/content_CVPR_2019/papers/Durand_Learning_a_Deep_ConvNet_for_Multi-Label_Classification_With_Partial_Labels_CVPR_2019_paper.pdf). It is a modeling assumption to test.

## Outcomes

The primary new-test endpoint is the fraction of annotated defective wafers both flagged and correctly identified by the highest-scoring pattern at a nominal 10% normal-alarm target. Set each model’s strict maximum-score cutoff from normal calibration maps using one-based order statistic ceil(0.90 × (n + 1)), capped at n. Report achieved normal flags, any-defect detection, annotated-pattern recall and top-one recognition alongside it. Also show the fixed 0.5 operating point. Report each seed and paired mean differences with 2,000 linked-lot bootstrap replicates, seed 8852. These intervals condition on the five fitted seeds and cutoffs.

Report source four-pattern exact recovery and other-mixture exact recovery at the fixed 0.5 label threshold. A candidate is promising only if it gains at least five points on the primary new-test endpoint with a positive lower interval bound, adds at most two points of normal flags at the upper interval bound, and loses at most two points on each source exact-recovery endpoint relative to the original baseline. Report all arms, including failed candidates. Five seeds and lots from one public source do not establish performance in a new fab.
