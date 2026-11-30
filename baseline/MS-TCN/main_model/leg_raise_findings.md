# Why the wrist model misses leg raises

The model is sensitive to how strongly the legs' movement appears at the wrist. On the 38 clips behind the reported result, it detected **0 of 343** reps in the lowest quarter of wrist rotation and **219 of 343** in the highest. Amplifying small movements in the same recordings recovered 189 reps in the lowest quarter with the same frozen weights.

![Detection by wrist motion and a five-rep example](six_exercise_kpis/leg_raise_analysis/leg_raise_diagnosis.png)

## Where the misses occur

The pictured row covers 22 sessions, 38 wrist clips and 1,372 labeled reps from participant folds 1, 3 and 4. The paired holdout excluded leg raise from training and validation. Rowing provided the selection exercise. Replaying the original checkpoint and cadence decoder reproduced the clip signatures and all seven archived counts for every leg-raise clip.

- **The detector frequently emits nothing during a labeled rep.** Of the 967 misses, 883 had zero overlap with any predicted interval. Fourteen of the 38 clips had zero matched reps. With 405 matches and 62 extras, the model issued just 467 counts for 1,372 labels.
- **The learned end signal frequently stays too weak to trigger the decoder.** Of the 967 missed reps, 753 had no confirmed neural end peak within 400 ms either side of the labeled end. The same check found a peak for 396 of 405 detected reps. This window diagnoses timing around the end. The published KPI uses one-to-one positive overlap over the whole rep.
- **Motion amplitude explains part of the failure directly.** Median wrist angular speed, measured as the root mean square over each rep, was 0.222 rad/s for misses and 0.516 rad/s for matches. Median acceleration variation was also smaller for misses, 0.95 versus 1.42 m/s². A wrist can move little during a leg raise. The existing physical recovery rule also requires a 30° out-and-back wrist excursion. The gain experiment shows that some weak recordings still carry countable information.
- **Fast reps explain few of the misses.** Only 62 of the 967 misses lasted less than one second. A change confined to fast-rep cadence has limited reach here.

## Wrist-only recovery

Use a second pass through the frozen model that increases small accelerometer and gyroscope movements. Preserve the slowly varying gravity component. Estimate gain from the trailing two seconds of wrist angular speed, with a maximum of 4×. Keep the original sensor values for the physical decoder. The branch uses wrist samples alone at inference.

For the exercise-agnostic model, **require evidence of periodic motion before adding an amplified prediction**. At a proposed end, the implementation checks whether the signed accelerometer and gyroscope waveforms repeat across three trailing cycles of comparable amplitude. It merges accepted candidates with the original predictions in emission order. This helps once a rhythm is established. Short or irregular sets can still go uncounted. The experiment requires two neural passes and uses the original confirmation clocks. On-device compute latency was not measured.

| Leg-raise replay | Matched / 1,372 | Recall | Extra counts | Extras during benchmark rest | Absolute clip count error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 405 | 29.5% | 62 | 55 | 66.0% |
| Halve start and end thresholds | 618 | 45.0% | 216 | 197 | 42.9% |
| Amplify weak motion | 841 | 61.3% | 146 | 119 | 32.7% |
| Amplify and require a similar preceding decoded rep | 414 | 30.2% | 63 | 55 | 65.2% |
| **Amplify and check periodicity in the raw signal** | **503** | **36.7%** | **72** | **54** | **58.1%** |

The periodicity check recovered 101 previously missed labels and lost three original matches under the benchmark's one-to-one matching. The number of clips with zero matches fell from 14 to three. Gain alone gave the largest reduction in leg-raise count error. Its false positives rose substantially in rest and on other exercises.

Measured from the labeled end to emission on the replay clock, median matched delay was 440 ms originally and 480 ms with the periodicity check. The 95th percentiles were 1,544 and 1,560 ms. These summaries include the different sets of matched reps in each arm.

| Participant fold | Labeled reps | Original recall | Recall with periodicity check | Recall with gain alone |
| --- | ---: | ---: | ---: | ---: |
| 1 | 504 | 34.1% | 41.9% | 73.4% |
| 3 | 420 | 40.7% | 48.6% | 68.8% |
| 4 | 448 | 13.8% | 19.6% | 40.6% |

## Cost outside leg raise

- On all 837 other-exercise clips in the pictured snapshot (32,487 labeled reps), the periodicity check raised recall from 84.18% to 84.56%, raised extras per labeled rep from 9.44% to 9.73%, and reduced absolute clip count error from 16.37% to 16.20%. Squat count error increased by 11 counts, and hip-thrust count error decreased by 22. Gain alone raised pooled count error to 17.80%.
- On the leg-raise fits' paired rowing validation clips, the periodicity check changed 1,144 matches to 1,147 and 170 extras to 173 over 1,872 labels. Gain alone produced 1,151 matches and 247 extras.
- In 3.69 hours of sampled labeled rest across the three folds, the original decoder emitted 298 false counts (80.8/hour), the periodicity check emitted 303 (82.1/hour), and gain alone emitted 422 (114.4/hour). These samples came from 276 one-minute held-out windows. Only covered rest frames contributed to the denominator. The clip KPI separately classifies extras by the label at their midpoint.
- As a supplemental check after fixing the rule, three previously unused wrist clips from two sessions had 109 leg raises. The original model detected 64, the periodicity check detected 65, and gain alone detected 74, with 0, 0, and 4 extras respectively. These sessions had unresolved workout-log offsets and are outside the official row. They were scored with the release wrist labels.

The periodicity check is the candidate to validate for general wrist-only use. The three reported folds informed its design and still miss 63.3% of leg raises. Freeze the rule before scoring folds 2 and 5, and compare leg-raise count error, other-exercise counts and false counts per rest hour. A training change worth testing is to teach the model low-amplitude cycles explicitly with attenuated training reps and quiet rest negatives. That training change has no measured result here.

If a waist sensor is available, the project also has a paired phase-model experiment in which adding waist motion raised leg-raise recall from 12.9% to 34.9% over five participant folds, with extras increasing from 0.8% to 2.3% of labeled reps. That experiment trained a different model with leg raises present. Testing waist fusion on the current unseen-exercise checkpoint would require a new matched experiment. [Paired wrist and waist experiment](../experiment_runs/wrist_first_gate/all_five_folds/comparison.csv)

## Reproduce the analysis

Run from the repository root with the project Python environment.

```bash
out=baseline/MS-TCN/main_model/six_exercise_kpis/leg_raise_analysis
.venv/bin/python -B baseline/MS-TCN/main_model/leg_raise_trial.py --output "$out"
.venv/bin/python -B baseline/MS-TCN/main_model/leg_raise_trial.py --other-exercises --output "$out"
.venv/bin/python -B baseline/MS-TCN/main_model/leg_raise_figure.py "$out"
```

After folds 2 and 5 have calibrated checkpoints and original benchmark rows, pass `--folds 2 5` and a separate output folder to the trial. The figure's excerpt is an illustrative recovery from a fold-3 clip with zero original matches. Each bar in the left panel uses the entire motion quartile.

[Trial implementation](leg_raise_trial.py) · [Per-rep diagnostics](six_exercise_kpis/leg_raise_analysis/reps.csv) · [Paired clip trials](six_exercise_kpis/leg_raise_analysis/clip_trials.csv) · [Other-exercise clips](six_exercise_kpis/leg_raise_analysis/other_exercises.csv) · [Sampled rest](six_exercise_kpis/leg_raise_analysis/sampled_rest.csv) · [Supplemental clips](six_exercise_kpis/leg_raise_analysis/supplemental.csv)
