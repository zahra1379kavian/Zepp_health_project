# Exercise-blind quiet-rep training

**Decision.** Keep the current model as the default. Training on attenuated real reps improved leg-raise recall on unamplified wrist input in every participant fold. It missed the 61.3% target on the original three folds, and some other exercises had higher count error.

## Comparison on the original 38 leg-raise clips

The original checkpoint and decoder reproduced the archived TP, FN, FP, rest and activity FP, and absolute count error on every clip. All rows below use the same 1,372 labeled reps from folds 1, 3 and 4.

| Training | Wrist input | TP | FN | Recall | FP | Absolute count error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Raw | 405 | 967 | 29.5% | 62 | 66.0% |
| Quiet-rep fine-tuning | Raw | 621 | 751 | 45.3% | 89 | 51.2% |
| Original | Adaptive gain up to 4× | 841 | 531 | **61.3%** | 146 | 32.7% |
| Quiet-rep fine-tuning | Adaptive gain up to 4× | 785 | 587 | 57.2% | 165 | 39.5% |

## Five-fold results

The replay covered 43 held-out participant IDs, 1,009 wrist clips and 38,487 labeled reps. Leg raise accounted for 65 clips and 2,280 reps. Within a fold, one checkpoint and decoder processed every exercise. Only the evaluator used exercise names to build clips and aggregate scores. Leg raise was excluded throughout training and validation. Rowing was excluded from training and used to select the original decoder. The other 12 exercises were represented in training on different participants. This is a paired test of a single exercise-blind detector per fold. The older 14-exercise figure used a different held-out-exercise checkpoint for each row.

| Training | Wrist input | Leg TP | Leg FN | Leg recall | Leg FP | Leg count error | Other 13 recall | Other 13 count error | Sampled rest FP/hour |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Raw | 554 | 1,726 | 24.3% | 79 | 72.2% | 86.8% | 16.4% | 68.7 |
| Matched fine-tuning control | Raw | 520 | 1,760 | 22.8% | 80 | 73.9% | 87.6% | 15.0% | 61.5 |
| Quiet-rep fine-tuning | Raw | 1,043 | 1,237 | 45.7% | 142 | 50.0% | 87.4% | 15.3% | 61.8 |
| Original | Up to 4× | 1,251 | 1,029 | 54.9% | 179 | 40.2% | 87.2% | 18.5% | 94.9 |
| Matched fine-tuning control | Up to 4× | 1,304 | 976 | 57.2% | 204 | 38.6% | 88.2% | 16.4% | 80.4 |
| Quiet-rep fine-tuning | Up to 4× | 1,373 | 907 | **60.2%** | 305 | 35.4% | 87.6% | 17.2% | 77.3 |

On raw input, attenuation added 523 leg-raise matches relative to the matched fine-tuning control. With amplified input, it added 69 matches and 101 false counts relative to that control. Count error uses the sum of absolute count differences within clips divided by labeled reps. The separate rest test used 6.15 hours of covered rest in sampled held-out windows.

At equal 4× gain, quiet-rep training reduced absolute count error on nine other exercises and increased it on four. Deadlift rose from 20.5% to 22.5%, hip thrust from 11.0% to 11.9%, lat pulldown from 10.8% to 11.1%, and rowing from 39.8% to 44.8%. Compared with the original unamplified model, the quiet-trained amplified model had higher count error on eight of the thirteen. [Full per-exercise results](six_exercise_kpis/quiet_rep_training/per_exercise.csv)

### Sensitivity to participant fold

| Fold | Labeled leg raises | Original TP, 4× | Quiet-trained TP, 4× | Difference |
| --- | ---: | ---: | ---: | ---: |
| 1 | 504 | 370 | 336 | −34 |
| 2, archived parent | 590 | 258 | 400 | +142 |
| 3 | 420 | 289 | 333 | +44 |
| 4 | 448 | 182 | 116 | −66 |
| 5 | 318 | 152 | 188 | +36 |

Fold 2 uses the historical post-edit checkpoint preserved in the repository's audit snapshot. It was outside the original KPI table. Both training arms start from that same archived parent, and all its comparisons use identical frozen decoder settings. This fold accounts for more than the five-fold net increase of 122 amplified matches. Across folds 1, 3, 4 and 5 alone, amplified recall changed from 58.8% to 57.6%. The raw-input improvement also held on those four folds, from 27.3% to 46.4%. [Fold counts](six_exercise_kpis/quiet_rep_training/per_fold.csv)

## Training and evaluation

- Started both fine-tuned models from the same gravity, similarity and synthetic-rep checkpoint in each fold. Used the same random seed, eight-window batches, loss, original normalization and 640 AdamW updates at a learning rate of 0.0001. The final update was fixed in advance. The exercise label never entered the network.
- Each batch contained three real rep windows and three copies of those windows. The control kept the copies at their original amplitude. The experimental arm drew one factor per copy, log-uniformly from 0.125 to 0.5. It reduced gyroscope amplitude, acceleration relative to the estimated gravity vector and changes in gravity direction, preserving gravity magnitude, timestamps and rep labels.
- Each batch also contained a training-rest window and a hard-negative window. The original amplified model screened 1,024 annotated rest windows per fold. Between 64 and 192 contained a decoded false rep wholly within the scored rest region. Every sixteenth update sampled a window containing a desk-reviewed confirmed-rest interval when available. The review file contained three such intervals overall, with one or two eligible per fold. Unreviewed and uncertain intervals had zero repetition-loss weight. The remaining mined negatives rely on wrist annotations and lack individual manual review.
- The original decoder thresholds and cadence settings were frozen for all replay arms. For folds 2 and 5 the experiment reproduced the parent model's existing rowing-validation calibration procedure in an isolated directory. The 4× condition applied the existing adaptive gain before neural inference. Physical recovery used the original motion. The reference benchmark scored positive-overlap one-to-one matches.
- The frozen-decoder confirmation times also apply to the trained models. For amplified input, the median and 95th-percentile emission delays on matched leg raises were 480 and 1,640 ms with the original model and 240 and 1,240 ms after quiet-rep training. Each summary covers its own set of matched reps.

Run the training and evaluation scripts from the repository root. The training script accepts `--device cuda` or `--device cpu`. The evaluation script defaults to all five folds and also generates the summary CSVs. Checkpoints, decoder files and training provenance for both arms are in the fold subdirectories.

[Training script](train_quiet_reps.py) · [Evaluation script](evaluate_quiet_reps.py) · [Checkpoints and results](six_exercise_kpis/quiet_rep_training/) · [Other 13 exercises pooled](six_exercise_kpis/quiet_rep_training/other_13.csv) · [Sampled rest](six_exercise_kpis/quiet_rep_training/rest_summary.csv)
