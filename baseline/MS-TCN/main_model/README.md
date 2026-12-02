# MS-TCN with gravity, similarity, and simulated reps

This variant uses gravity-aligned wrist inputs, causal motion similarity, and synthetic repetitions in training. Each exercise-fold checkpoint is then fine-tuned on real reps with short, high-angular-speed cycles oversampled. It uses the MS-TCN complete-rep head with repetition boundaries derived from phase annotations.

At inference, one pass through the frozen network amplifies weak wrist motion for every exercise. The trailing two seconds of gyroscope data set the gain. Angular-speed RMS at or below 0.125 rad/s gives 4× gain, at or above 0.5 rad/s gives 1×, and intermediate values use 0.5 divided by RMS. The gain scales gyroscope readings and acceleration relative to estimated gravity. Waveform and cadence recovery still use the recorded wrist signals. The same rule runs in streaming prediction and clip replay and resets at sensor gaps. Set `amplify_weak_motion` to `false` in the decoder JSON's `config` object to disable gain.

- [worker.py](worker.py) trains the parent exercise holdouts. [train_short_fast.py](train_short_fast.py) builds the fine-tuned checkpoints and their bound decoders under [oversampled_holdouts/](oversampled_holdouts/). The shared implementation is in [mstcn](../mstcn/).
- [replay.py](replay.py) waits for all 70 exercise-by-participant-fold fits, then scores the held-out clips. [render.py](render.py) writes the full KPI table and figure to `kpis/`.
- [six_exercise_holdouts/](six_exercise_holdouts/) contains the original six-exercise holdouts, with the fold-1 squat fit in [pilot/](pilot/). The current decoder's positive-overlap KPIs are available as a [CSV](six_exercise_kpis/holdout_kpis.csv) and [figure](six_exercise_kpis/holdout_kpis.png). The overall row pools clips from all available exercise folds.
- [holdouts/](holdouts/) contains the additional fits and their logs. [assignments.json](assignments.json) indexes both sets of fits.
- [pilot/](pilot/) contains the initial fold-1 training runs. [coordinate_mac.py](coordinate_mac.py) handles jobs assigned to the Mac.

At inference, [motion cycle recovery](../mstcn/motion_cycles.py) uses the six signed wrist accelerometer and gyroscope channels to find an out-and-back rotation lasting 0.64–4.8 s. It confirms the candidate if its mean at-station probability reaches 0.50 or a similar recent motion cycle appeared within 12 s. A physical end requires three further samples (120 ms). Learned and physical events are merged in emission order, with the learned event first on ties. This applies to the causal, zero-lookahead gravity + similarity + synthetic complete-rep model with learned starts. Set `recover_motion_cycles` to `false` in the decoder JSON's `config` object to replay the neural decoder alone.

After each counted rep, the six-exercise decoder checks whether a confirmed neural end belongs to a second, fast rep. The new start must fall within 200 ms of the preceding end, and the new rep must last 400–960 ms. A waveform similarity of 0.80 to the preceding cycle is sufficient. A similarity of 0.70 is sufficient when the wrist gyroscope reverses direction and the candidate duration agrees with **both** preceding rep durations. The two preceding reps must also be separated by at most 200 ms. Both rules require accelerometer and gyroscope amplitudes within 0.5–2 times those of the reference cycle. The check uses the existing neural end confirmation delay and runs for every exercise.

Each parent fit selects its cadence tolerance (40, 80, or 120 ms) on the paired validation exercise using the existing participant split. Selection minimizes the sum of missed and extra reps, breaking ties by clip count error, rest false positives, and then tighter tolerance. The fit's `cadence_decoder.json` records all three trials and the selected setting. The fine-tuned checkpoint inherits these settings. The benchmark, streaming prediction and full-session evaluation load its bundled decoder and verify its checkpoint hash. The original parent's `decoder.json` reproduces the reversal-plus-waveform rule. A cadence tolerance of zero uses the strong waveform rule alone.

The learned-start decoder halves the valid-start threshold for a first rep or a proposed
start at least 400 ms after the last accepted end, if both the end probability and
the at-station probability are at least 0.80. This applies to streaming and clip
replay, including existing checkpoints. Set both `recover_motion_cycles` and
`recover_starts_after_gap` to `false` to reproduce the original decoder.
The [start-recovery-only KPIs](six_exercise_kpis/holdout_kpis_start_recovery.csv)
use the same 30 fits and their saved thresholds. The [remaining curl misses from that replay](six_exercise_kpis/biceps_curl_remaining_misses.csv)
give clip-relative frame indices at 25 Hz. Each reason describes the end candidate
that passed the most decoder checks within 400 ms of the labeled end. Ties favor
the candidate closest to the label.

Run the scripts from the repository root. To regenerate the assignment index, use `python baseline/MS-TCN/main_model/worker.py manifest`.

The matched comparison uses the 60 exercise-fold fits, 875 clips and 33,859 labeled reps in the original figure. To reproduce the original and amplified tables on this fixed cohort, run the following commands with the project Python environment.

```bash
model_dir=baseline/MS-TCN/main_model
snapshot="$model_dir/six_exercise_kpis/unamplified/replayed_clips_available.json"
python "$model_dir/replay.py" --snapshot "$snapshot" --unamplified
python "$model_dir/render.py" --available --unamplified
python "$model_dir/replay.py" --snapshot "$snapshot"
python "$model_dir/render.py" --available --parent
```

The control replay verifies the archived clip scores and emission delays. Both replays check the clip and decoder signatures. The original table and its clip records are archived in [unamplified/](six_exercise_kpis/unamplified/).

### Short, fast rep oversampling

Each of the 70 fits uses 192 fine-tuning updates. Three of eight windows per batch contain a complete rep of at most 1.5 s with gyroscope RMS in the top quarter of that fit's eligible training reps. Three windows sample ordinary positives and two sample rest. The original subject partitions exclude evaluation participants from training. Both the held-out exercise and its paired validation exercise are excluded from the training pools. The five verified pull-up checkpoints come from the [matched training trial](six_exercise_kpis/short_fast_trial/summary.csv).

To reproduce the 14-exercise figure and table, run from the repository root. The trainer verifies completed checkpoints on rerun and resumes outstanding fits.

```bash
model_dir=baseline/MS-TCN/main_model
python "$model_dir/calibrate_cadence.py" --available
python "$model_dir/train_short_fast.py"
python "$model_dir/replay.py" --available
python "$model_dir/render.py" --available
```

For the matched pre-fine-tuning control on the same clips, pass `--available --parent` to both replay and rendering. The [control table](six_exercise_kpis/before_oversampling/holdout_kpis.csv) and its clip records are stored separately.

For streaming inference with one of the fine-tuned checkpoints, pass its weights to the normal predictor. Keep the fit directory structure so it can load the bound settings.

```bash
python -m baseline.mstcn predict --input wrist.csv --output predictions \
  --checkpoint baseline/MS-TCN/main_model/oversampled_holdouts/fold_1/pull-up/model/best.pt
```

To regenerate the original six-exercise figure and CSV, run calibration without `--available` and pass `--six-exercises` to replay and rendering.

### Independent NewStrength training

Use the server's CUDA-enabled Python from the repository root. The import joins
each wrist's phases to its own 25 Hz sensor timestamps. A bout contributes
repetition targets only if that wrist has a complete phase 1 → phase 2 cycle.

```bash
data=baseline/MS-TCN/prepared_datasets/NewStrength_20261127
run=baseline/MS-TCN/experiment_runs/NewStrength_20261127/main_model
python -m baseline.mstcn prepare-newstrength \
  --annotations NewStrength_20261127/new_strength_raw --output "$data"
python baseline/MS-TCN/main_model/train_newstrength.py --data "$data" --output "$run" --jobs 2
```

Each of the five participant folds starts from random weights. The latest
model stages use that fold's training wrists for normalization, synthetic
augmentation, and 192 short, fast rep oversampling updates. The validation
wrists select the thresholds and cadence tolerance. The held-out bout scores
include up to five seconds of adjacent annotated rest on either side.
`holdout_kpis.csv` pools positive-overlap counts across test folds. Each fold's
`oversampled/` directory contains its final checkpoint and matching decoder.
