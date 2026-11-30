# MS-TCN with gravity, similarity, and simulated reps

This variant uses gravity-aligned wrist inputs, causal motion similarity, and synthetic repetitions in training. It uses the MS-TCN complete-rep head with repetition boundaries derived from phase annotations.

- [worker.py](worker.py) defines the training recipe and the additional exercise holdouts. The shared implementation is in [mstcn](../mstcn/).
- [replay.py](replay.py) waits for all 70 exercise-by-participant-fold fits, then scores the held-out clips. [render.py](render.py) writes the full KPI table and figure to `kpis/`.
- [six_exercise_holdouts/](six_exercise_holdouts/) contains the original 30 fits. Their saved positive-overlap KPIs are available as a [CSV](six_exercise_kpis/holdout_kpis.csv) and [figure](six_exercise_kpis/holdout_kpis.png).
- [holdouts/](holdouts/) contains the additional fits and their logs. [assignments.json](assignments.json) indexes both sets of fits.
- [pilot/](pilot/) contains the initial fold-1 training runs. [coordinate_mac.py](coordinate_mac.py) handles jobs assigned to the Mac.

The learned-start decoder halves the valid-start threshold for a first rep or a proposed
start at least 400 ms after the last accepted end, if both the end probability and
the at-station probability are at least 0.80. This applies to streaming and clip
replay, including existing checkpoints. Set `recover_starts_after_gap` to `false` in
the decoder JSON's `config` object to reproduce the original rule.
The [updated six-exercise KPIs](six_exercise_kpis/holdout_kpis_start_recovery.csv)
use the original 30 fits and their saved thresholds. The [remaining curl misses](six_exercise_kpis/biceps_curl_remaining_misses.csv)
give clip-relative frame indices at 25 Hz. Each reason describes the end candidate
that passed the most decoder checks within 400 ms of the labeled end. Ties favor
the candidate closest to the label.

Run the scripts from the repository root. To regenerate the assignment index, use `python baseline/MS-TCN/main_model/worker.py manifest`.
