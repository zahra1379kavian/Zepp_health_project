# MS-TCN for strength training

The [gravity, similarity, and simulated-rep model](main_model/README.md) has its training and replay scripts, holdout fits, and KPI tables in `main_model/`.

## Compare with the Feishu wrist release

Open the [all-model comparison PDF](experiment_runs/feishu_wrist_rep_comparison/all_models_summary/wrist_model_comparison.pdf) for the overview. For the phase model, open the [overall chart](experiment_runs/feishu_wrist_rep_comparison/phase_sequence_model/all_five_folds/test_metrics.png), the [per-exercise table](experiment_runs/feishu_wrist_rep_comparison/phase_sequence_model/all_five_folds/table_results.png), or the [prediction examples](experiment_runs/feishu_wrist_rep_comparison/phase_sequence_model/all_five_folds/prediction_examples).

Under `experiment_runs/feishu_wrist_rep_comparison/`, the four run folders identify how each model finds a rep.

| Folder | Method |
| --- | --- |
| `phase_sequence_model/` | Pairs predicted movement phases |
| `start_end_boundary_model/` | Detects rep starts and ends |
| `rep_end_with_learned_start/` | Detects each end and selects its start with a learned model |
| `previous_rep_end_as_start/` | Uses the preceding detected end as the next start |

The [shared benchmark](../rep_benchmark/evaluate.py) replays each fold's frozen checkpoint on the release's wrist clips. From the project root, install the existing MS-TCN requirements and run:

```bash
runs=baseline/MS-TCN/experiment_runs
python -m baseline.mstcn reference-benchmark \
  --run-dir "$runs/wrist_cross_validation/cross_validation" \
  --model-name "MS-TCN phase" --output "$runs/feishu_wrist_rep_comparison/phase_sequence_model"
```

Use a fresh output directory for a new run. The [MS-TCN adapter](mstcn/analyses/reference.py) also accepts boundary and complete-rep checkpoints. Use `--start-rule previous_end` for the previous-end decoder. Weights, normalization and validation-selected thresholds come from the individual folds.

**Future model API.** Call `evaluate(raw, output, model_name, fold_subjects, load_model)` from `baseline.rep_benchmark.evaluate`. Supply subject IDs under `train`, `validation` and `test` for folds 1–5. The phase run's `manifest.json` lists the shared test assignment for every available session. Checkpoint selection and threshold tuning belong on training-side subjects. Each `load_model(fold)` returns an adapter with JSON-serializable `metadata` identifying the checkpoint, features, lookahead, decoder and buffering, and a `predict(t_ms, sensors)` method. Start with fresh state at every call. The inputs are the clip's sensor timestamps and an N × 9 raw array ordered as accelerometer XYZ, gyroscope XYZ and magnetometer XYZ. The predictor receives no activity or ground truth. Use integer, clip-relative sample indices:

```python
from baseline.rep_benchmark.protocol import Prediction

# One interval starts at sample 20, ends just before sample 68,
# and is reported when sample 70 is available.
prediction = Prediction([{"start": 20, "end": 68, "reported_at": 70}])
```

`reported_at` is optional for offline models. Supply the model's actual emission time for online comparisons. Optional `traces` maps probability names to one value per frame for prediction figures. The MS-TCN adapter replays its causal network plus configured lookahead and decoder confirmation, resetting on timestamp gaps. Reported delay measures emission relative to the labeled end on the 25 Hz replay clock. The reference runner uses a 10 s window, 2 s stride and 1 s front context. The published wrist KPI table gives no measured end-to-end delay.

**Outputs.** `intervals.jsonl` records the labeled intervals, predictions and clip signatures. `test_metrics_detailed.csv` has one row per session, wrist and exercise. `all_five_folds/` and `local_fold_5_only/` contain the PDF-style tables, release-code figures, count/duration errors, matched reporting delays and published comparison columns. Within each, `per_exercise_results/` holds the exercise-specific charts and tables. Figures in `prediction_examples/` show the best and worst clip F1 for push-up, deadlift and leg raise, with a 30 s excerpt selected for matched or missed/extra reps. Re-render a saved run with `python -m baseline.rep_benchmark.report RUN`.

**Cohort.** The release manifest contains 53 sessions. Only `20260529_DQTQDQTQ` and `20260529_JCLQJCLQ` are missing locally. Keep the 43 original MS-TCN held-out subject assignments and use the release fold number for previously unused subjects. The reference's activity labels determine the scored clips, including the five-second margins. Four local sessions yield zero eligible clips. The local fifth fold follows MS-TCN's assignments. Use the PDF's final-fold values as published context only.

**Scoring.** The release matches each labeled rep to the unused prediction with the greatest positive overlap. TP%, FN% and FP% all divide by labeled reps. The release splits FP by the midpoint label and pools counts across all clips before computing rates. The other MS-TCN commands retain the full-session analyses and endpoint-tolerance F1.

- `mstcn/` contains the causal segmentation model, command-line entry point, tests, and analysis code.
- `prepared_datasets/` contains `separate_wrist_streams/` (version 4), `single_wrist_per_session/` (version 2), and the historical `waist_sensor/` dataset (version 1).
- `experiment_runs/` contains `wrist_cross_validation/`, `sensor_ablation_fold_1/`, `leave_one_exercise_out_fold_1/`, and `job_launches/`.

The `baseline/mstcn` symlink provides the Python package name for `python -m baseline.mstcn`.

The default method uses a **station/NULL head + dense NULL/phase1/phase2 head**.
The user has validated **phase1 → phase2** as one complete repetition. Boundaries
are derived from the predicted phase sequence. An explicit start/end-head
baseline remains available with `train --repetition-head boundary`.
It uses wrist signals only. The authoritative targets are the matching wrist
column of each reliable `label.csv` in `strength_training_data_clean`.
No separate repetition-reference file is required for the default run.

## Train MS-TCN to find complete reps

Select `--repetition-head complete` for endpoint-only training and replay.
Every 40 ms the model estimates the probability of a rep end and the probability
of being at a station. At a confirmed end peak, it scores the preceding 150
frames as possible starts and has a separate “no valid start” choice. Validation
selects thresholds for the end peak and the probability that a valid start
exists. The decoder emits the first rep as soon as it has both endpoints.
Station presence is used only to group emitted reps into sets.

These commands run both models on the prepared data from the repository root.

```bash
data=baseline/MS-TCN/prepared_datasets/separate_wrist_streams
runs=baseline/MS-TCN/experiment_runs
python -m baseline.mstcn run --data "$data" --repetition-head complete \
  --rest-reviews "$runs/complete_rep_review/reviewed.json" --output "$runs/complete_rep_cv"
python -m baseline.mstcn run --data "$data" --repetition-head boundary \
  --output "$runs/boundary_rep_cv"
```

The review file is optional. Both commands use the same participant folds and
endpoint tolerances. Compare `by_tolerance["400"].segmentation.f1` between the
reports. The complete-rep report also scores `previous_end` on exactly the same
end peaks. This baseline uses the preceding detected end as the start and needs
two peaks to emit its first rep. Both 200 ms and 400 ms scores require both
endpoints to match the same reference.

**Labels.** On the existing version-4 dataset, training and evaluation read
paired timestamps from each stream's `references.json`. Those references were
originally extracted under the dataset's phase-order convention. To use
independent endpoint annotations, run `prepare --reference-mode endpoints --references FILE --output DIR`
and pass that directory as `--data`. Each repetition needs only `start_ms` and
`end_ms`. The wrist column of `label.csv` supplies station presence and can contain just `rest` and
`at_station`. This preparation path produces no phase targets.

For example, a recording starting at 100000 ms could have this reference file.
Replace the session ID, location, times and annotation provenance with the actual
values. Coverage identifies intervals with exhaustive annotations, including
rest. Each exclusive rep end must fall inside its coverage interval.

```json
{
  "version": 1,
  "sessions": {
    "example_session": {
      "validated": true,
      "location": "left_wrist",
      "source": "manually timestamped recording",
      "convention": "first movement sample through exclusive completion time",
      "coverage": [{"start_ms": 100000, "end_ms": 110000}],
      "repetitions": [{"start_ms": 101200, "end_ms": 103600}]
    }
  }
}
```

**Training.** The end target tapers over ±2 frames (±80 ms). The selector learns
the labeled start at the true end and at nearby shifted ends. All starts within
six seconds compete, including the midpoint and the previous rep's start when
in range. Mid-rep false ends and the current model's peaks in certified rest
teach the selector to reject an end. Sensor gaps reset the six-second history.
The default decoder confirms peaks with two later frames (80 ms).
For the complete-rep model with learned starts, pass `--refine-end` to `evaluate`
or `predict` to average the timestamps within four frames on either side of each
end peak, weighted by end probability. This uses the same peak thresholds and
waits for four later frames (160 ms). At the start of a continuous segment where
four earlier frames are unavailable, the decoder uses the peak timestamp.

**Review rest predictions.** This command generates a fresh review list from
the original baseline's held-out predictions.

```bash
python -m baseline.mstcn mine-rest --data "$data" \
  --predictions "$runs/wrist_cross_validation/cross_validation" \
  --output "$runs/rest_candidates.json"
```

Review intervals containing at least three consecutive predictions in certified
rest. Set `review` to `confirmed_rest`, `contains_reps`, or `uncertain`, then pass
the file with `--rest-reviews`. Confirmed rest receives triple weight in the
repetition losses. Unreviewed, uncertain and mislabeled intervals are masked.
Each fold applies review decisions only to its training streams.

## Additional analyses

### Wrist-first phase fusion

Run the three-way online comparison from the workspace root. Choose a fresh output directory.

```bash
.venv/bin/python -Bu -m baseline.mstcn.analyses.wrist_gate \
  --output baseline/MS-TCN/experiment_runs/wrist_first_gate
```

The default runs fold 5 first and then folds 1–4. Use `--folds 5` for a single-fold run. The analysis loads the wrist checkpoints from `wrist_cross_validation`, the synchronized accelerometer and gyroscope arrays from the sensor ablation, and the saved Feishu phase benchmark's subject and clip assignments.

The wrist baseline supplies phase and station probabilities. A small network learns an additive correction to the wrist log phase probabilities using wrist and waist motion. A second network learns a weight between zero and one for mixing the corrected probabilities with the original wrist probabilities. Its inputs include both phase distributions and both sensors' motion over trailing windows of 1, 5, 15 and 40 samples. All three arms use the original fold's station scores and decoder. At missing waist timestamps, each arm uses the wrist phase probabilities. All heads run with zero model lookahead.

The fused path trains on the fold's training participants. The gate fits on a subset of the validation participants. The remaining validation participants select epochs by phase loss. Each fold saves these assignments in `fit.json` and the fitted heads and normalization in `heads.pt`. The test scorer uses identical release clips for all arms. Each fold writes `comparison.csv`, per-arm online tables and delay summaries, and `clips.csv` with waist availability, mean gate weight, and reps recovered or lost relative to wrist only. `coverage.json` records the number of wrist replays whose event intervals differ from the archived benchmark. The five-fold run also writes pooled results under `all_five_folds/`.

### Sensor ablations and exercise holdouts

- [Sensor and model ablations](mstcn/analyses/sensor_ablation/README.md): baseline,
  520 ms lookahead, accelerometer + gyroscope, training augmentation, their
  combination, and paired wrist + waist fusion with a matched wrist control.
- [Leave-one-exercise-out](mstcn/analyses/leave_one_exercise_out/README.md) runs five
  exercise holdouts by default on a fixed participant split. A phase-only model
  counts repetitions, and a model trained with all exercises measures the
  effect of withholding each exercise.

Both commands use the existing prepared version-4 dataset, create separate
output/data views, and keep every subject's wrists together. The descriptions
below describe the default wrist-only experiment.

The default uses **every available wrist as its own stream**. Both wrists from
the same subject always stay in the same training, validation, or test fold.
Each stream uses its own wrist labels and sensor-availability mask, preserving
side-specific annotation differences. Inputs remain nine channels from one wrist;
either wrist can be used at inference. No waist signal or waist label is used.
Explicit `--location left_wrist` and `--location right_wrist` runs remain available.

## Step 3.1 offline teacher

After step 2 selects a student, repeat its all-exercise and confirmed exercise-holdout
fits with `--acausal`. Copy its inputs, model, training settings and reviewed rest
file. The teacher uses centered convolutions in every stage. With the default
three stages and six layers it can see up to 189 future samples (7.56 seconds).
Training windows include real context on both sides. Full-session evaluation
resets at gaps and reports the teacher's predictions at session end.

From the workspace root, set the Bash array `fit` to the selected student's
shared training arguments, including `--data`, `--repetition-head complete`,
`--rep-inputs`, and any selected similarity or synthetic-training flags.

For a Fold 1 pilot, fit the all-exercise pair and the three screen exercise
pairs with the same settings and device.

```bash
pilot=baseline/MS-TCN/experiment_runs/step_3_1/pilot
for role in student teacher; do
  extra=()
  if [[ $role == teacher ]]; then extra=(--acausal); fi
  .venv/bin/python -m baseline.mstcn cross-validate "${fit[@]}" "${extra[@]}" \
    --folds 5 --subject-fold 1 --output "$pilot/${role}_cv"
  .venv/bin/python -m baseline.mstcn leave-one-exercise-out "${fit[@]}" "${extra[@]}" \
    --subject-folds 5 --subject-fold 1 --protocol paired --exercises screen \
    --output "$pilot/${role}_holdouts"
done
.venv/bin/python -m baseline.mstcn compare-teacher --pilot \
  --student-cv "$pilot/student_cv" --teacher-cv "$pilot/teacher_cv" \
  --student-holdouts "$pilot/student_holdouts/report.json" \
  --teacher-holdouts "$pilot/teacher_holdouts/report.json" \
  --output "$pilot/pilot_comparison.json"
```

The pilot records first- and last-rep recall, overall and unseen F1, and false
reps per rest hour across the holdout fits. The full comparison supplies the
distillation decision. To extend either all-exercise pilot to five folds, use
the same output and training settings with `--resume-completed` and omit
`--subject-fold 1`.

Use the same fold numbers as the student's confirmation. For the default
confirmation on folds 1 and 2, the commands are

```bash
out=baseline/MS-TCN/experiment_runs/step_3_1
.venv/bin/python -m baseline.mstcn cross-validate "${fit[@]}" --acausal \
  --folds 5 --output "$out/all_exercise_cv"
for fold in 1 2; do
  .venv/bin/python -m baseline.mstcn leave-one-exercise-out "${fit[@]}" --acausal \
    --protocol paired --exercises confirm --subject-fold "$fold" --output "$out/holdouts_$fold"
done
```

Set `student_cv` to the selected student's completed all-exercise CV directory.
Set the Bash array `student_holdouts` to its paired report files covering all
six confirmed exercises on the same folds, including any reused screen fits.

```bash
.venv/bin/python -m baseline.mstcn compare-teacher \
  --student-cv "$student_cv" --student-holdouts "${student_holdouts[@]}" \
  --teacher-cv "$out/all_exercise_cv" --teacher-holdouts "$out"/holdouts_*/report.json \
  --output "$out/decision.json"
```

The decision reports pooled first- and last-rep recall and overall F1 from the
five all-exercise test folds. Unseen F1 pools counts within each withheld exercise
and averages the six exercise scores equally. All four metrics use ±400 ms for
both endpoints. `proceed_to_step_3_3` is true if first-rep recall gains at least
0.15 or mean unseen F1 gains at least 0.05 over the streaming student.

## Step 3.2 lookahead sweep

The sweep reuses the selected step-2 student at 0 ms and trains students at
160, 320, 480 and 640 ms on the same fold-1 training subjects. It copies the
student's inputs and training settings and tunes each decoder on validation.
The step-3.1 all-exercise teacher supplies the recall target. Its unseen-exercise
results and its distillation decision are unnecessary for this sweep.

From the workspace root, set `student_cv` to the selected step-2 all-exercise CV
directory. For runs using the step-2 reviewed rest file, the command is

```bash
runs=baseline/MS-TCN/experiment_runs
.venv/bin/python -m baseline.mstcn lookahead-sweep \
  --student-cv "$student_cv" --teacher-cv "$runs/step_3_1/all_exercise_cv" \
  --rest-reviews "$runs/complete_rep_review/reviewed.json" --output "$runs/step_3_2"
```

Omit `--rest-reviews` when the source models were trained without that file.
Use `--stage fit` without `--teacher-cv` to train the four delayed students
as soon as the selected step-2 fold-1 fit is available. Use `--stage screen`
when the matching fold-1 teacher is available, then `--stage confirm` when
the other four folds are ready. All stages reuse completed candidate fits
from the same output directory.

- **Selection.** `screen.json` reports first- and last-rep recall at ±400 ms for
  each wait on fold-1 validation. For each position where the teacher improves
  over 0 ms, a candidate must recover at least 80% of that improvement. A
  position with zero or negative teacher gain has no improvement to recover.
  The smallest qualifying wait wins. If no candidate qualifies, selection is null.
- **Timing.** Delay runs from the labeled rep end to the time the decoder emits
  a matched rep. It includes lookahead and decoder confirmation. The 95th
  percentile must be strictly below 1000 ms. A candidate with no matched
  reps has no measurable delay and cannot qualify. Timing uses sensor timestamps
  and excludes hardware transport and processing time.
- **Confirmation.** `confirmation.json` reports the locked wait against each
  fold's 0-ms student and teacher on held-out test subjects. It gives per-fold
  results and a pooled decision. Pooled recall uses total hits and labeled
  reps, and pooled delay uses all individual matched-rep delays.

## Step 3.3 distillation

After step 3.1 qualifies the teacher, train a streaming student on the same
fold. Set `lookahead_ms` to the chosen student delay from step 3.2. From the
workspace root, this example runs fold 1 with the reviewed rest file.

```bash
runs=baseline/MS-TCN/experiment_runs
teacher_cv="$runs/step_3_1/all_exercise_cv"
.venv/bin/python -m baseline.mstcn distill \
  --teacher-fold "$teacher_cv/fold_1" --ceiling-decision "$runs/step_3_1/decision.json" \
  --lookahead-ms "$lookahead_ms" --rest-reviews "$runs/complete_rep_review/reviewed.json" \
  --output "$runs/step_3_3/fold_1"
```

For a first comparison against an undistilled student at the same lookahead,
add `--soft-target-pilot` and use a separate output directory. This fits one
student with both KL weights set to 1. Human labels and soft teacher targets
provide the supervision. The passing Step 3.1 decision is still required.

Repeat for each subject fold using its own teacher and output directory. For
an exercise holdout, supply that exercise's teacher folder with its masked
data view. The paired selection exercise supplies its validation score, and
the winner's `test/held_out_report.json` scores the unseen exercise. Omit
`--rest-reviews` if the teacher fit omitted it.

- **End timing.** On every valid training target frame, the student matches
  the frozen teacher's end probability with binary KL at temperature 2,
  scaled by 2². This includes frames without rep annotations. Both models
  reset at data gaps. Padding, overlapping window context and unavailable
  student lookahead are excluded from the loss.
- **Rep starts.** At each labeled end and each end reported by the teacher's
  validation-selected decoder, the student matches the teacher's full
  distribution over 150 possible start frames and the no-start choice.
  This KL uses temperature 1. A shared end timestamp contributes once.
- **Extra training labels.** Accept a teacher rep when its joint confidence
  (end probability times chosen-start probability) exceeds 0.9 and every
  sample from start through end is valid and masked for rep supervision.
  The accepted interval receives the usual end and start targets. Human
  references, certified negatives and station labels retain their original
  supervision. Extra labels are used only in training.
- **Selection.** Try all nine independent pairs of weights from 0.3, 1 and 3.
  Select by validation F1 at ±400 ms, breaking ties by lower validation
  count error. Exact ties keep the first pair in ascending end/start weight
  order. `selection.json` names the winning checkpoint and decoder. The
  winner's `test/report.json` holds its held-out scores. Each trial also
  records its training-stream pseudo reps and distillation losses. The
  saved student works with the usual sensor-only `predict` command.

For the optional curriculum, add `--two-second-teacher` to the original
`--acausal` teacher fit in a new directory. This limits the network to at
most 50 future samples across all stages. Run `distill` with that teacher
and `--validation-only`. Then run `distill` with the full teacher in a new
output directory, passing the first pass's selected checkpoint via
`--initial-student`. Use validation to compare schedules. Running the
chosen schedule again without `--validation-only` reuses completed trials
and evaluates the selected student once on test subjects.

## Exactly what to run

From the repository root, set up Python once:

```bash
cd /home/arjun/zahra
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r baseline/MS-TCN/mstcn/requirements.txt
```

This workspace has the version-4 dataset at
`baseline/MS-TCN/prepared_datasets/separate_wrist_streams`. To prepare it on a
fresh checkout, run:

```bash
python -m baseline.mstcn prepare \
  --output baseline/MS-TCN/prepared_datasets/separate_wrist_streams
```

Run the full five-fold experiment:

```bash
python -m baseline.mstcn run \
  --data baseline/MS-TCN/prepared_datasets/separate_wrist_streams \
  --output baseline/MS-TCN/experiment_runs/wrist_cross_validation \
  --folds 5 --epochs 30 --device cpu \
  --tolerance-ms 400 --report-tolerances-ms 200 400
```

Version-2 and version-3 datasets must be prepared again for the main experiment:
they retained one wrist per session. Version 4 records stream IDs as
`<source_session>__<side>`, with the original session, subject, and wrist side
stored separately in the manifest. Old checkpoints remain usable for replay;
learning from both wrists requires retraining.

`run` now calls **cross-validate**, training both heads separately in each fold.
It selects checkpoints by validation repetition F1 (independent of station labels),
breaking ties with wrist-stream count MAE. It uses a fixed decoder and the declared
selection tolerance during checkpoint selection, then tunes thresholds on
validation subjects. All held-out test predictions are pooled for the main report.
There is no station-only fallback. Training prints progress every
100 batches. CPU training can take substantial time; the command runs up to
30 epochs with early stopping. Use `--device cuda` only if your environment has
compatible GPU PyTorch installed. `--max-steps` caps loss batches only; checkpoint
selection always decodes the complete validation sessions.

To invoke cross-validation directly on prepared data, use:

```bash
python -m baseline.mstcn cross-validate \
  --data baseline/MS-TCN/prepared_datasets/separate_wrist_streams \
  --output baseline/MS-TCN/experiment_runs/wrist_cross_validation_direct \
  --folds 5 --epochs 30 --tolerance-ms 400 --report-tolerances-ms 200 400
```

Each subject appears in exactly one test fold. The next fold supplies validation
subjects; the remaining folds train. Normalization and loss weights are refitted
for every fold. Checkpoints and decoder thresholds use only that fold's validation
subjects. `report.json` pools held-out predictions and reports fold F1 mean and
standard deviation, per-side scores, and subject-macro F1 at every reporting
tolerance. `fold_*/` retains individual models, splits, and reports.
Five folds with 43 subjects gives 8–9 test subjects per fold and tests all 43.

On a fresh checkout without prepared data, omit `--data`:

```bash
python -m baseline.mstcn run \
  --output baseline/MS-TCN/experiment_runs/wrist_cross_validation_fresh \
  --epochs 30 --device cpu
```

That also prepares the wrist inputs and targets automatically, under the run's
`data/` directory. Output directories are never overwritten. To repeat an
experiment, use a new output directory. `run` writes its main report under
`cross_validation/report.json`; direct `cross-validate` writes `report.json` in
its output directory. Use these cross-validation results for headline numbers.

To continue after an interruption while retaining completed folds, stop the old
process, move the incomplete `fold_N/` directory to a backup outside
`cross_validation/`, and invoke `cross-validate` with the original settings and
`--resume-completed --output baseline/MS-TCN/experiment_runs/wrist_cross_validation/cross_validation`.
Completed folds are checked against the dataset, splits, model configuration,
decoder and saved test scores before reuse. Missing folds train from epoch 1;
incomplete folds are refused rather than overwritten. This resumes between folds,
not within a fold: `best.pt` does not contain the optimizer state needed for an
exact continuation of interrupted epochs.

The entry point is `__main__.py`; run it as the module above so its imports work.
You do not need to run `prepare_data.py`, the demographics analysis, or the
synthetic demo before this experiment.

## Repetition diagnostics

Read `by_tolerance["400"]["segmentation"]` for station-independent results.
Extras and misses use the same one-to-one endpoint matching as F1. An extra's
midpoint places it inside a real rep, in a gap within a reference set, or in
labeled rest. Other labeled activity, such as a hold or setup outside a set, has
its own count. An unmatched reference is an overlap miss if any emitted
prediction overlaps it by a positive amount, even if that
prediction was matched to another rep or excluded from extra-rep scoring.

Reference sets group consecutive certified reps of the same exercise with gaps
of at most 10 seconds and no intervening rest, station change or coverage break.
A singleton counts as first and last. In a two-rep set the second rep also counts
as last. Middle covers the third through the penultimate rep. Duration bands
have cutoffs at 1, 2 and 3 seconds. The report includes the denominator of each
recall and missed-set rate. Delay is measured from the reference end to the
announcement for matched reps, in milliseconds. The p95 is the earliest observed
delay by which at least 95% were reported. Negative delays indicate early reports.

Regenerate diagnostics for a completed cross-validation run using its saved test
predictions and fold-local reference data.

```bash
runs=baseline/MS-TCN/experiment_runs
python -m baseline.mstcn rescore \
  --predictions "$runs/wrist_cross_validation/cross_validation" \
  --output "$runs/wrist_cross_validation/report_with_rep_diagnostics.json"
```

For a single evaluation, pass its `test/` directory as `--predictions` and the
original prepared dataset as `--data` if the fold has no `data/` directory.
Complete-rep runs that started before this update saved the previous-end scores
but omitted that rule's decoded predictions. To get its full breakdown, run
`evaluate` with each fold's `data/`, `model/best.pt` and `decoder.json`,
writing to a fresh output directory. The learned start rule's evaluation also
reports the previous-end comparison.

## Outputs

| File under `baseline/MS-TCN/experiment_runs/wrist_cross_validation/cross_validation/` | Contents |
| --- | --- |
| `report.json` | Main pooled cross-validation report, per side and at 200/400 ms |
| `folds.json` | Fold membership and fold metrics |
| `fold_*/model/best.pt` | Each fold's best two-head checkpoint |
| `fold_*/model/history.json` | Losses and validation repetition/count metrics |
| `fold_*/decoder.json` | Validation-selected thresholds and selection tolerance |
| `fold_*/test/report.json` | That fold's held-out classification, count and timing metrics |
| `fold_*/test/<stream>.json` | Predicted repetitions, holds, sets, and scores at each tolerance |

Every predicted repetition contains its station, `start_ms`, `end_ms`, confidence,
and sample-time `reported_at_ms`. A session's counts are aggregated by predicted
station, including `unknown` when station evidence is weak. Station uncertainty
does not discard a completed cycle. Reference count scores cover eligible intervals with complete phase
cycles; excluded or incomplete reference regions are reported separately.
Pooled counts and hours are **wrist-stream observations**, not distinct workout
totals: paired wrists observe the same physical repetitions. Reports count unique
subjects separately and include per-side results plus subject-macro F1.

## How label.csv becomes repetition targets

You confirmed that the `label.csv` files are reliable and that a full repetition
is phase1 followed by phase2. The code uses those files directly:

1. A bout is a continuous run of the same normalized exercise label. Rest or a
   different exercise ends it. This is only a reference-conversion step; bout
   boundaries are never supplied to the inference model.
2. Pair `phase1 → phase2` only. An initial `phase2` is incomplete and cannot
   reverse the repetition convention. A later complete pair remains eligible.
3. Include same-exercise transitions between those two phases in the repetition.
   End the repetition immediately after the second phase. A trailing transition
   is not part of the completed repetition and never becomes an extra repetition.
4. Repeated runs of the same phase separated by same-exercise transitions are
   treated as a paused continuation of that phase.
5. Discard unpaired phases and recording-edge-truncated cycles from boundary
   training/scoring. Never accept a cycle crossing rest, another exercise, a
   missing sensor sample, or an excluded interval. Those intervals can still
   train the station head when its inputs and labels are eligible.
6. Plank is a static hold and has no repetition count.

The dense targets retain phase labels throughout each accepted cycle. Internal
transition pauses continue the preceding phase; transitions outside cycles,
rest, and plank use the phase head's NULL target. Incomplete or excluded phase
regions are masked. These transition/pause rules are operational conventions;
the user's validation specifically confirmed the phase order.

All intervals use `[start_ms, end_ms)` on the session's 40 ms grid. The start
impulse is at the first phase's start; the end impulse is at the first sample
after the second phase ends. A shared end/start tick can have both targets set.
A completed cycle's known end remains supervised if the next phase is incomplete.

For example:

```text
rest | phase1 | transition | phase2 | transition | phase1 | phase2 | rest
       <-------- rep 1 ----------->              <---- rep 2 ---->
```

Label reliability and phase order are user-confirmed; no independent video audit
was performed by this code review. The convention and validation source are saved
in the dataset manifest; the convention is copied into checkpoints and reports.
Each session also has `reference_audit.json`, listing the chosen label column,
accepted cycles, and rejected intervals. This makes the reported counts traceable
to the original labels without changing the source files.

## Verified wrist data and checks

Version-4 preparation retained **77 streams from 43 subjects/source sessions**,
including **34 sessions with both wrists**, after the existing exclusions:

| Side | Streams | Eligible stream-hours | Repetition-reference observations |
| --- | ---: | ---: | ---: |
| Left | 39 | 67.1624 | 19,849 |
| Right | 38 | 65.6840 | 18,637 |

The five test folds contain **9, 9, 9, 8, and 8 subjects**. Every subject's
available wrists stay together. The previous 21,277-reference preparation used
only one wrist per source session and is a historical artifact.

The 72-test regression suite passed. A three-fold synthetic experiment with
16 streams from eight subjects verified training, tuning, pooled evaluation,
per-side metrics, both timing tolerances, and sensor-only prediction. Synthetic
training was deliberately short and does not establish model accuracy. Prior real
training checks in `mstcn/verification.json` describe the historical boundary model.
Full held-out repetition performance and the <1 second true reporting-delay goal
still need to be measured by the full experiment.

The original plan's exclusions remain in force. Four complete sessions are
excluded as specified in `plan.md`. Three more have unresolved log offsets:
`20260602_SSCDLRFV`, `20260603_MGTNMGTNOWZB`, and
`20260605_DQTQVVZPOGPA`. `20260617_WTTALRFVDQTQ` has an `Other` entry with `/`
in both time fields, so its affected interval cannot be located. These are
exclusion-timing issues, separate from your confirmation of label reliability.
All eight exclusions and their reasons are in `manifest.json`.

## Individual commands, if needed

These commands operate on the diagnostic single split. Use them for development;
publish numbers from `run` or `cross-validate` above. A standalone `evaluate`
report is explicitly marked `single_split_diagnostic`:

```bash
python -m baseline.mstcn prepare \
  --location wrist --reference-mode labels \
  --output baseline/MS-TCN/prepared_datasets/wrist_manual

python -m baseline.mstcn train \
  --data baseline/MS-TCN/prepared_datasets/wrist_manual \
  --output baseline/MS-TCN/experiment_runs/wrist_manual/model --epochs 30

python -m baseline.mstcn tune \
  --data baseline/MS-TCN/prepared_datasets/wrist_manual \
  --checkpoint baseline/MS-TCN/experiment_runs/wrist_manual/model/best.pt \
  --tolerance-ms 400 \
  --output baseline/MS-TCN/experiment_runs/wrist_manual/decoder.json

python -m baseline.mstcn evaluate \
  --data baseline/MS-TCN/prepared_datasets/wrist_manual \
  --checkpoint baseline/MS-TCN/experiment_runs/wrist_manual/model/best.pt \
  --decoder baseline/MS-TCN/experiment_runs/wrist_manual/decoder.json \
  --split test --output baseline/MS-TCN/experiment_runs/wrist_manual/test
```

The default **selection tolerance** is 400 ms at each endpoint. Declare it before
examining test results; `tune` stores it and selects thresholds only on validation
subjects. Reporting defaults to **200 and 400 ms**, using the exact same decoded
predictions and thresholds for both. No extra inference or tolerance-specific
tuning is performed. `--report-tolerances-ms` accepts additional tolerances; the
selection tolerance is always included. Read `by_tolerance["200"]` and
`by_tolerance["400"]`, and the corresponding entries under `per_side`. Top-level
`segmentation` and `repetitions` retain the selection-tolerance results for
compatibility. The `segmentation` report matches boundaries independently of station;
the `repetitions` report additionally requires station agreement. Matching is
one-to-one, maximizing match count before minimizing timing error. Predictions
are matched against all retained references **before** coverage filtering; only
unmatched predictions outside certified coverage are unscored. Both metrics and
their count tables use this rule, including threshold and checkpoint selection.
Reports include missed/extra reps, start/end MAE, count MAE and exact-count
accuracy per session/station, per-subject and per-exercise results, macro F1,
per-class precision/recall, confusion matrix and false exercise events per rest hour.

`--reference-mode none` and `train --station-only` remain available as explicit
diagnostics. They are not used by the full wrist experiment. Independently
specified reference JSONs can still override automatic conversion using
`prepare --references FILE`; entries must identify the actual selected
`left_wrist` or `right_wrist` location. A session can provide both using
`{"wrists": {"left_wrist": <entry>, "right_wrist": <entry>}}`. A legacy single-side
entry certifies only that side; the other side gets no repetition supervision or
coverage. External references default to the boundary
head because they need not certify phase labels. Their schema is implemented in
`data.reference_targets()` and shown by the synthetic demo's `references.json`.

## Prediction from sensors only

After the full run, replay a wrist CSV without supplying any labels:

```bash
python -m baseline.mstcn predict \
  --checkpoint baseline/MS-TCN/experiment_runs/wrist_cross_validation/cross_validation/fold_1/model/best.pt \
  --decoder baseline/MS-TCN/experiment_runs/wrist_cross_validation/cross_validation/fold_1/decoder.json \
  --input strength_training/strength_training_data_clean/20260602_LRFVFZEIVGAM/left_wrist.csv \
  --chunk 1 --output baseline/MS-TCN/experiment_runs/wrist_prediction
```

This writes `events.jsonl`, `frames.csv`, and `predictions.json`. The example
shows the input format; headline held-out scores come from cross-validation.
Prediction reads only `sync_timestamp` and the nine wrist sensor channels.
Embedded label columns are ignored. The timestamp is alignment metadata, not a
model feature. Raw prediction is unscored and does not read workout-log exclusions.
Named waist files and old waist checkpoints are rejected.

`DenseMSTCN.stream()` and `RepDecoder.step()` can be used in a live sensor loop.
The CLI replays a CSV, not a hardware driver. At 25 Hz, `--chunk 1` adds no
intentional input buffering. The decoder confirms phase changes over three
frames (80 ms after the boundary), preserving the original boundary timestamp.
The boundary-head baseline likewise uses a local peak with two future frames,
rather than the first threshold crossing. `reported_at_ms` includes this delay;
CSV runtime reports list decoder delay separately from chunk buffering.
Sensor gaps reset the network and decoder. Incomplete
cycles at gaps, timeouts, or EOF are not emitted. Plank holds are reported as
durations, and sets are a secondary grouping using a 10 second gap.

Runtime timings include compute and buffering relative to **predicted** ends.
True reporting delay also includes error relative to the reference end, transport,
and processing backlog. `matched_reported_before_1s_fraction` accepts an early
report only after endpoint-tolerant matching; early reports are also counted in
`matched_early_report_fraction`. The older `matched_reported_0_to_999ms_fraction`
remains as a stricter diagnostic. Exactly 1,000 ms fails the deadline. These
fractions cover matched reps only; recall accounts for missed reps. Causality
alone does not prove the <1 second requirement.

## Architecture and data handling

This is a causal adaptation of
[MS-TCN (Abu Farha and Gall, CVPR 2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Abu_Farha_MS-TCN_Multi-Stage_Temporal_Convolutional_Network_for_Action_Segmentation_CVPR_2019_paper.html),
with continuous inertial localization motivated by
[WEAR (Bock et al., IMWUT 2024)](https://mariusbock.github.io/wear/).
The original MS-TCN uses symmetric convolutions and one action head; causal
padding and the repetition heads are additions here. This does not
reproduce the WEAR benchmark architectures.

The default model has 3 stages, 6 dilated residual layers per stage, and 64
channels. Its history is 378 past samples (15.12 seconds), with no future
lookahead in the network. Each stage has 16 station logits and 3 phase logits.
Refinement consumes predicted probabilities; no true station IDs or boundaries
are inference inputs. The loss is the mean over stages of weighted station
cross-entropy, 0.15 times truncated station log-probability smoothing, and masked
weighted phase cross-entropy. Phase logits are not temporally smoothed. The
boundary baseline uses masked BCE instead. All weights come from training subjects.

Sensors join exactly to `label.csv` on `sync_timestamp`. No interpolation or
forward fill occurs. Only each stream's matching wrist label column supplies
targets. The nine features are `acc_x/y/z`, `gyro_x/y/z`, and `mag_x/y/z`.
Normalization is fitted only on eligible training samples. Windows include
causal context but do not cross exclusion or sensor gaps. Cached streaming is
tested against full causal inference.

Calibration, `Other`, and sled-pull intervals are excluded from standard training
and evaluation. The separate sled-pull mask is `probe.npy`; existing rest labels
cannot score unseen-exercise detection. NULL means category-relative rest, not
an unknown-exercise detector. A weak station prediction is reported as `unknown`
without vetoing the phase-derived count. This removes the known-class gate but
does not demonstrate generalization to unseen exercises; that requires the
separate probe with suitable repetition references. Confident plank predictions
remain duration-only.

## Tests and source files

```bash
python -m unittest discover -s baseline/MS-TCN/mstcn/tests -v
python -m baseline.mstcn demo \
  --output baseline/MS-TCN/experiment_runs/my_wrist_demo
```

| File under `mstcn/` | Responsibility |
| --- | --- |
| `__main__.py` | CLI, including the single `run` entry point |
| `data.py` | Wrist selection, joins, masks, phase conversion, splits, normalization |
| `model.py` | Causal two-head model, losses, cached inference |
| `decode.py` | Rep pairing, plank holds, secondary sets |
| `metrics.py` | One-to-one matching, classification, count and timing metrics |
| `runner.py` | Full pipeline, training, tuning, evaluation, inference |
| `tests/test_pipeline.py` | Causality, exclusion, phase-pairing, wrist-only and metric checks |
| `verification.json` | Recorded execution checks and package versions |

Previous waist datasets/checkpoints are historical artifacts and cannot be used
with this wrist-only method.
