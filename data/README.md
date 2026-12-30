# Reproducing the numerical comparisons

Anonymous ICME Submission

Start with `supplement/supplement.pdf`. The files in data/ contain matched counts and aggregate measurements. They contain no dermoscopic photographs, patient records or training checkpoints.

## Recompute

With Python 3.10+ and NumPy installed, run `python data/verify_counts.py` from the unzipped directory. No network, GPU or model weights are used. The program checks the three seeds and their mean, sample SD, minimum and maximum for every method, dataset and outcome. It then rebuilds each full-minus-control image bootstrap interval from 10,000 common draws. Its inputs allow the numerical comparisons to be repeated without distributing the original images. It does not retrain the networks.

## Units

* counts.csv uses evaluation-set indices for images in sorted order, starting at 0. Within PH2 each index is the same image for both sources. The 122,628 rows equal 22 configurations times three seeds times (650 + 808 + 2 × 200). Each row stores pooled-count inputs TP, FP and FN and the image Boundary IoU in [0,1].
* summary.csv and source_scores.csv are percentages. PH2 means are computed after scoring each source separately. paired.csv gives full minus control in percentage points. All pointwise intervals condition on the available fits.
* offsets.csv and offset_means.csv report percentages for horizontal or vertical circular displacements of the weight field. Opposite displacements at 128 coincide. The separate method shift moves 128 pixels on both axes.
* changes.csv contains integer counts of flips from equal to AB, of corrections among flips, and of two-sided band pixels. localization.csv gives corresponding percentages with conditional intervals.
* timing.csv contains synchronized milliseconds for one image. Runtime measures exclude disk access and data transfer.

## Method keys

U is the independent U-Net baseline. A and B mean U-Net plus region evidence or contour evidence respectively. AB is the data key for DermaRoute, which uses both with spatial routing. mid and deep use transformer blocks 6 and 12 respectively. joint concatenates the two grids. pair averages the two readout logits without U-Net. Ultra denotes the UltraLBM-UNet architecture trained under the common protocol. equal and average denote three-way equal logits and mean probability. reverse exchanges the spatial weights. constant uses the image mean of r. w7 and w31 change window width. pixel uses 4u(1-u), soft its neighborhood mean q, var four times the spatial variance v, and binary the mixture after thresholding u. fix25 and fix75 are fixed fields of 0.25 and 0.75. The choice of method was exploratory. Fixed main results use the 15-pixel rule.

## Main tables and figures

* fan_v2_table1.csv transcribes the 16 published comparison rows from Fan et al., UltraLBM-UNet, arXiv:2512.21584v2, Table 1 (PDF page 9). Venue labels and local reference numbers follow that table. Its two UltraLBM rows show no venue. Blank fields denote unavailable data. U-Lite and MambaU-Lite lack mobile timings. The reported PH2 results cover two training sources and three seeds.
* Tables 1 and 2 use matched_scores.csv. It contains global IoU, global Dice, Boundary IoU and foreground recall for ten predictors, with all three seeds, means and sample SDs. Table 1 uses paired.csv for the matched U-Net gains and fan_v2_table1.csv for the separate published rows. The complete published comparison is in S8b.
* Table 3 uses main_effects.csv for 36 matched differences, with the full set in paired.csv. The per-seed branch comparisons in S1c use branch_additions.csv. Add region subtracts B from AB. Add contour subtracts A from AB. The two increments have different baselines.
* Table 4 uses localization.csv and local_effects.csv. The change rate ratio compares mean flip rates inside and outside the annotation band. A net correction is one fewer pixel error. A negative count means more errors. Image comparisons in S9a use image_comparisons.csv with each image averaged over seeds and available sources. A tie has absolute difference at most 1e-8 pp.
* Table 5 uses inference.csv for median latency, throughput, memory use and dense compute. Each configuration has 200 entries in timing.csv. The parameter counts are in dense_macs.csv. See dense_macs.md for the scope of operation counts and dense_macs.py for the calculation.
* cases.csv records the 48 predictions shown in Figure 5 of this study. image_iou and boundary_iou are fractions. matching.csv records the two independent retrieval scores for the four case references from Figure 5 of Fan et al. Source image identities are represented by the zero-based indices used in counts.csv. The published predictions are not part of our counts.

* depth_difference.csv gives block 6 minus block 12 for Boundary IoU and miss rate. The latter equals block 12 minus block 6 for recall. The Introduction reports these differences averaged over seeds 42, 43 and 44. decision_traces.csv records two illustrative corrections from the first ISIC 2018 evaluation image, seed 42. P is (83, 186) and Q is (177, 219), with zero-based column and row. Equal and routed probabilities refer to the same three clipped logits. On this image routing corrects 506 labels and introduces 362 errors relative to equal logits. module_gains.csv gives paired gains over U-Net in Fig. 3, in percentage points, including all three seeds and their sample standard deviation. shift_loss.csv gives Boundary IoU losses in percentage points for each seed and the mean at each tested axial displacement in Fig. 4. A negative loss denotes improvement. case_bars.csv reports the individual IoUs and four-case averages plotted in Fig. 5, separately from the full test scores.
* loss_curves.csv, loss_mean.csv and loss_provenance.csv provide the data for Fig. S7a. See loss_notes.md for aggregation, checkpoints and logged objectives. Fig. S7b uses paired.csv and localization.csv. The intervals in Fig. S7b use paired image resampling, whereas the faint symbols in Fig. 3 show individual seeds. Solid symbols represent three-seed means. Arrows compare single branches with the full model within each dataset.

