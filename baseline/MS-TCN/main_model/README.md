# MS-TCN with gravity, similarity, and simulated reps

This variant uses gravity-aligned wrist inputs, causal motion similarity, and synthetic repetitions in training. It uses the MS-TCN complete-rep head with repetition boundaries derived from phase annotations.

At inference, one pass through the frozen network amplifies weak wrist motion for every exercise. The trailing two seconds of gyroscope data set the gain. Angular-speed RMS at or below 0.125 rad/s gives 4× gain, at or above 0.5 rad/s gives 1×, and intermediate values use 0.5 divided by RMS. The gain scales gyroscope readings and acceleration relative to estimated gravity. Waveform and cadence recovery still use the recorded wrist signals. The same rule runs in streaming prediction and clip replay and resets at sensor gaps. Set `amplify_weak_motion` to `false` in the decoder JSON's `config` object to disable gain.

- [worker.py](worker.py) defines the training recipe and the additional exercise holdouts. The shared implementation is in [mstcn](../mstcn/).
- [replay.py](replay.py) waits for all 70 exercise-by-participant-fold fits, then scores the held-out clips. [render.py](render.py) writes the full KPI table and figure to `kpis/`.
- [six_exercise_holdouts/](six_exercise_holdouts/) contains the original six-exercise holdouts, with the fold-1 squat fit in [pilot/](pilot/). The current decoder's positive-overlap KPIs are available as a [CSV](six_exercise_kpis/holdout_kpis.csv) and [figure](six_exercise_kpis/holdout_kpis.png). The overall row pools clips from all available exercise folds.
- [holdouts/](holdouts/) contains the additional fits and their logs. [assignments.json](assignments.json) indexes both sets of fits.
- [pilot/](pilot/) contains the initial fold-1 training runs. [coordinate_mac.py](coordinate_mac.py) handles jobs assigned to the Mac.

At inference, [motion cycle recovery](../mstcn/motion_cycles.py) uses the six signed wrist accelerometer and gyroscope channels to find an out-and-back rotation lasting 0.64–4.8 s. It confirms the candidate if its mean at-station probability reaches 0.50 or a similar recent motion cycle appeared within 12 s. A physical end requires three further samples (120 ms). Learned and physical events are merged in emission order, with the learned event first on ties. This applies to the causal, zero-lookahead gravity + similarity + synthetic complete-rep model with learned starts. Set `recover_motion_cycles` to `false` in the decoder JSON's `config` object to replay the neural decoder alone.

After each counted rep, the six-exercise decoder checks whether a confirmed neural end belongs to a second, fast rep. The new start must fall within 200 ms of the preceding end, and the new rep must last 400–960 ms. A waveform similarity of 0.80 to the preceding cycle is sufficient. A similarity of 0.70 is sufficient when the wrist gyroscope reverses direction and the candidate duration agrees with **both** preceding rep durations. The two preceding reps must also be separated by at most 200 ms. Both rules require accelerometer and gyroscope amplitudes within 0.5–2 times those of the reference cycle. The check uses the existing neural end confirmation delay and runs for every exercise.

Each fit selects its cadence tolerance (40, 80, or 120 ms) on the paired validation exercise using the existing participant split. Selection minimizes the sum of missed and extra reps, breaking ties by clip count error, rest false positives, and then tighter tolerance. The fit's `cadence_decoder.json` records all three trials and the selected setting. The wrist benchmark adapter loads it when present. For streaming inference, pass that file to `--decoder`. The original `decoder.json` reproduces the reversal-plus-waveform rule. A cadence tolerance of zero uses the strong waveform rule alone.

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
python "$model_dir/render.py" --available
```

The control replay verifies the archived clip scores and emission delays. Both replays check the clip and decoder signatures. The original table and its clip records are archived in [unamplified/](six_exercise_kpis/unamplified/).

The updated 68-fit figure enables a lower start-confidence threshold when the wrist shows three consecutive cycles at a consistent pace. At a confirmed neural end, the decoder tests periods of 0.64–3.2 s within 20% of the proposed rep duration. Each adjacent pair needs mean accelerometer and gyroscope waveform similarity of at least 0.70, comparable motion amplitudes, and centered gyroscope RMS of at least 0.12 rad/s in all three cycles. A match halves the ordinary learned-start threshold. The rule uses sensor history through the proposed end and the existing confirmation delay. Enable it in streaming or full-session evaluation by setting `relax_start_on_cadence` to `true` in the decoder JSON's `config` object.

The pull-up training trial used 192 fine-tuning updates for each arm of each fold. Three of eight windows per batch were drawn from either the ordinary positive pool or windows containing a complete rep of at most 1.5 s in the top quarter of training-rep angular speed. Both arms used the same three other positive draws, two rest draws, checkpoint and frozen decoder settings. Pull-ups and squats were excluded from training. The training comparison in the figure footer uses only the five pull-up fits. [Pooled results](six_exercise_kpis/short_fast_trial/summary.csv) · [Results by fold](six_exercise_kpis/short_fast_trial/per_fold.csv)

To reproduce the updated figure on the same 979 clips, run from the repository root. The original figure, table and clip records are in [published/](six_exercise_kpis/short_fast_trial/published/).

```bash
model_dir=baseline/MS-TCN/main_model
snapshot="$model_dir/six_exercise_kpis/short_fast_trial/published/replayed_clips_available.json"
python "$model_dir/short_fast_trial.py" --device cpu --snapshot "$snapshot" --cadence-starts
python "$model_dir/replay.py" --snapshot "$snapshot" --cadence-starts
python "$model_dir/render.py" --available --pull-up-trial
```

To update the KPI figure and CSV with finished holdout folds, run calibration, replay, and rendering from the repository root. The CSV records the exact participant folds for each exercise. Repeat the commands as more fits finish.

```bash
python baseline/MS-TCN/main_model/calibrate_cadence.py --available
python baseline/MS-TCN/main_model/replay.py --available --cadence-starts
python baseline/MS-TCN/main_model/render.py --available
```

To regenerate the original six-exercise figure and CSV, run calibration without `--available` and pass `--six-exercises` to replay and rendering.
