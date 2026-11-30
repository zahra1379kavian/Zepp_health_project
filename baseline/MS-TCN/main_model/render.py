import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import pandas as pd

from baseline.rep_benchmark.report import summaries

WORK = Path(__file__).parent
OUTPUT = WORK / 'kpis'
EXERCISES = {
    'Overall': 'Overall (14 exercises)',
    'Overall minus leg raise, crunch': 'Overall excluding crunch and leg raise',
    'push-up': 'Push-up',
    'deadlift': 'Deadlift',
    'squat': 'Squat',
    'leg_raise': 'Leg raise',
    'lat_pulldown': 'Lat pulldown',
    'overhead_press_(ohp)': 'Overhead press',
    'lunges': 'Lunges',
    'hip_thrust': 'Hip thrust',
    'dips': 'Dips',
    'pull-up': 'Pull-up',
    'bench_press': 'Bench press',
    'biceps_curls': 'Biceps curls',
    'rowing': 'Rowing',
    'crunch': 'Crunch',
}
RATES = ['TP_pct', 'FN_pct', 'FP_pct', 'FP_rest_pct', 'FP_activity_pct', 'cnt_error_pct']
SIX = ('biceps_curls', 'lat_pulldown', 'push-up', 'overhead_press_(ohp)', 'squat', 'hip_thrust')
EXERCISE_ORDER = (*SIX, 'deadlift', 'leg_raise', 'lunges', 'dips', 'pull-up', 'bench_press', 'rowing', 'crunch')
EXPECTED_FITS = 5 * len(EXERCISE_ORDER)
HEADERS = ['Activity', 'TP %', 'FN %', 'FP %', 'FP rest %', 'FP act %', 'Count error %']


def configure_font():
    family = 'Times New Roman'
    try:
        font_manager.findfont(family, fallback_to_default=False)
        font_manager.findfont(font_manager.FontProperties(family=family, weight='bold'),
                              fallback_to_default=False)
    except ValueError:
        family = 'STIXGeneral'
    matplotlib.rcParams['font.family'] = family
    actual = font_manager.FontProperties(fname=font_manager.findfont(family)).get_name()
    assert actual == family, (family, actual)
    return family


def render(summary, clip_count, path, labels, six, decoder, available_fits=None):
    configure_font()
    figure = plt.figure(figsize=(10.5, 4.6) if six else (10.8, 7.4), facecolor='white')
    ink = '#142437'
    secondary = '#45566b'
    figure.text(.042, .925 if six else .943, 'Gravity + Similarity + Simulated Reps',
                fontsize=24, weight='bold', color=ink)
    overall_reps = int(summary.loc['Overall', 'total'])
    coverage = (f'Five participant folds  ·  {clip_count:,} clips  ·  {overall_reps:,} labeled reps'
                if available_fits is None else f'{available_fits}/{EXPECTED_FITS} exercise-fold fits')
    subtitle = f'{decoder}  ·  Unseen exercises'
    if available_fits is None and not six:
        figure.text(.043, .858, coverage, fontsize=10.5, color=secondary)
    else:
        subtitle += f'  ·  {coverage}'
    figure.text(.043, .841 if six else .895, subtitle,
                fontsize=11.5, color=secondary)
    bbox = [.041, .16, .918, .605] if six else [.041, .100, .918, .739]
    if available_fits is not None:
        bbox = [.041, .125, .918, .714]
    for dist, alpha in ((.008, .035), (.004, .06), (.002, .09)):
        figure.patches.append(FancyBboxPatch((bbox[0] + dist / 3, bbox[1] - dist), bbox[2], bbox[3],
                              boxstyle='round,pad=0,rounding_size=0.006',
                              transform=figure.transFigure, facecolor='#162d4a',
                              edgecolor='none', alpha=alpha, zorder=0))
    axis = figure.add_axes([0, 0, 1, 1], zorder=1)
    axis.axis('off')
    values = [[labels[activity], *[f'{row[metric]:.1f}%' for metric in RATES]]
              for activity, row in summary.iterrows()]
    table = axis.table(cellText=values, colLabels=HEADERS, bbox=bbox, cellLoc='center',
                       colWidths=[.24, .113, .113, .113, .13, .13, .161] if six else
                                 [.33, .095, .095, .095, .115, .115, .155])
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    for (row, column), cell in table.get_celld().items():
        cell.set_linewidth(.55)
        cell.set_edgecolor('#c2cdd9')
        if row == 0:
            cell.set_facecolor('#3b5f8f')
            cell.set_text_props(color='white', weight='bold')
        elif summary.index[row-1].startswith('Overall'):
            cell.set_facecolor('#dce8f6')
            cell.set_text_props(color=ink, weight='bold')
        else:
            cell.set_facecolor('#f4f7fa' if row % 2 else '#ffffff')
            cell.set_text_props(color=ink)
        if column == 0:
            cell.PAD = .073
            cell.get_text().set_ha('left')
    if available_fits is None:
        notes = [(.088 if six else .061, 'Positive-overlap matching. All rates use labeled reps (TP + FN).'),
                 (.044 if six else .035, 'Count error sums the absolute count difference within each clip.')]
    else:
        complete = available_fits == EXPECTED_FITS
        coverage = 'all five participant folds' if complete else 'the available folds'
        partial = '' if complete else 'Partial rows show completed participant folds. '
        notes = [(.091, f'Overall pools {clip_count:,} clips and {overall_reps:,} labeled reps across {coverage}.'),
                 (.064, partial + 'All rates use labeled reps (TP + FN).'),
                 (.037, 'Positive-overlap matching. Count error sums the absolute count difference within each clip.')]
    for y, note in notes:
        figure.text(.043, y, note, fontsize=10.5, color=secondary)
    figure.savefig(path, dpi=210, facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--six-exercises', action='store_true', help='Render the original six exercise holdouts.')
    mode.add_argument('--available', action='store_true', help='Render the available cadence results across exercises.')
    parser.add_argument('--unamplified', action='store_true', help='Render the archived unamplified control.')
    parser.add_argument('--parent', action='store_true', help='Render the matched pre-fine-tuning control.')
    args = parser.parse_args()
    if args.unamplified and not args.available:
        parser.error('--unamplified requires --available')
    if args.parent and (not args.available or args.unamplified):
        parser.error('--parent requires the amplified --available cohort')
    six = args.six_exercises
    output = WORK / 'six_exercise_kpis' if six or args.available else OUTPUT
    if args.unamplified:
        output = output / 'unamplified'
    elif args.parent:
        output = output / 'before_oversampling'
    source = output if six or args.available else WORK
    filename = 'replayed_clips_available.json' if args.available else 'replayed_clips.json'
    clips = pd.DataFrame(json.loads((source / filename).read_text()))
    summary = summaries(clips).set_index('activity')
    available_fits = None
    if args.available:
        folds = clips.groupby('activity')['fold'].agg(lambda values: sorted(set(values))).to_dict()
        available_fits = sum(map(len, folds.values()))
        labels = {'Overall': f'Overall ({len(folds)} exercises)'}
        complete = {exercise for exercise, fold_ids in folds.items() if len(fold_ids) == 5}
        if available_fits == EXPECTED_FITS:
            complete.add('Overall')
        folds['Overall'] = sorted(clips['fold'].unique())
        for exercise in EXERCISE_ORDER:
            if exercise in folds:
                count = len(folds[exercise])
                labels[exercise] = EXERCISES[exercise] + (f' ({count}/5 folds)' if count < 5 else '')
    else:
        labels = {'Overall': 'Overall (six exercises)', **{e: EXERCISES[e] for e in SIX}} if six else EXERCISES
    assert set(clips.activity) == {e for e in labels if not e.startswith('Overall')}
    summary = summary.loc[list(labels)]
    output.mkdir(exist_ok=True)
    export = summary[['total', 'TP', 'FN', 'FP', 'FP_rest', 'FP_activity', 'cnt_error', *RATES]].copy()
    if args.available:
        export.insert(0, 'participant_folds', [','.join(map(str, folds[e])) for e in export.index])
        export.insert(0, 'status', ['complete' if e in complete else 'provisional' for e in export.index])
    export_labels = {**EXERCISES, 'Overall': labels['Overall']} if args.available else labels
    export.index = pd.Index([export_labels[activity] for activity in export.index], name='Activity')
    fresh_starts = clips.get('recover_fast_reps', pd.Series(False, index=clips.index))
    if fresh_starts.nunique(dropna=False) != 1:
        raise ValueError("Clips were replayed with different fresh-start settings")
    decoder = 'Motion cycles + fresh starts' if fresh_starts.iloc[0] else 'Motion-cycle recovery'
    if args.available and 'fast_rep_cadence_frames' not in clips:
        raise ValueError('Available-fold results require cadence calibration.')
    if 'fast_rep_cadence_frames' in clips:
        if clips.fast_rep_cadence_frames.isna().any():
            raise ValueError("Missing cadence settings for some clips")
        decoder = 'Waveform + cadence recovery'
    gain = clips.get('amplify_weak_motion', pd.Series(False, index=clips.index))
    if gain.nunique(dropna=False) != 1 or gain.isna().any():
        raise ValueError('Clip amplification settings must agree.')
    if gain.iloc[0]:
        decoder += '  ·  Adaptive gain up to 4×'
    oversampled = clips.get('short_fast_oversampling', pd.Series(False, index=clips.index))
    if oversampled.isna().any() or oversampled.nunique() != 1:
        raise ValueError('Clips mix training recipes.')
    if oversampled.iloc[0]:
        decoder = 'Short, fast rep oversampling  ·  ' + decoder
    render(summary, len(clips), output / 'holdout_kpis.png', labels, six, decoder, available_fits)
    export.to_csv(output / 'holdout_kpis.csv', float_format='%.6f')
    print(export.to_string(float_format=lambda value: f'{value:.2f}'))
    f1 = 2 * summary['TP'] / (2 * summary['TP'] + summary['FN'] + summary['FP'])
    print('Pooled overlap F1', round(100 * f1.iloc[0], 3))
    print('Exercise macro overlap F1', round(100 * f1[~f1.index.str.startswith('Overall')].mean(), 3))
    print('Font', matplotlib.rcParams['font.family'])
    print(output.resolve())


if __name__ == '__main__':
    main()
