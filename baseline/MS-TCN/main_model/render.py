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


def render(summary, clip_count, path, labels, six, decoder):
    configure_font()
    figure = plt.figure(figsize=(10.5, 4.6) if six else (10.8, 7.4), facecolor='white')
    ink = '#142437'
    secondary = '#45566b'
    figure.text(.042, .925 if six else .943, 'Gravity + Similarity + Simulated Reps',
                fontsize=24, weight='bold', color=ink)
    figure.text(.043, .841 if six else .895,
                f'{decoder}  ·  Unseen exercises  ·  Five participant folds  ·  {clip_count:,} clips  ·  '
                f'{int(summary.loc["Overall", "total"]):,} labeled reps', fontsize=11.5, color=secondary)
    bbox = [.041, .16, .918, .605] if six else [.041, .100, .918, .739]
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
    figure.text(.043, .088 if six else .061, 'Positive-overlap matching. All rates use labeled reps (TP + FN).',
                fontsize=10.5, color=secondary)
    figure.text(.043, .044 if six else .035, 'Count error sums the absolute count difference within each clip.',
                fontsize=10.5, color=secondary)
    figure.savefig(path, dpi=210, facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--six-exercises', action='store_true', help='Render the original six exercise holdouts.')
    six = parser.parse_args().six_exercises
    output = WORK / 'six_exercise_kpis' if six else OUTPUT
    source = output if six else WORK
    clips = pd.DataFrame(json.loads((source / 'replayed_clips.json').read_text()))
    labels = {'Overall': 'Overall (six exercises)', **{e: EXERCISES[e] for e in SIX}} if six else EXERCISES
    assert set(clips.activity) == {e for e in labels if not e.startswith('Overall')}
    summary = summaries(clips).set_index('activity').loc[list(labels)]
    output.mkdir(exist_ok=True)
    export = summary[['total', 'TP', 'FN', 'FP', 'FP_rest', 'FP_activity', 'cnt_error', *RATES]].copy()
    export.index = pd.Index([labels[activity] for activity in export.index], name='Activity')
    export.to_csv(output / 'holdout_kpis.csv', float_format='%.6f')
    fresh_starts = clips.get('recover_fast_reps', pd.Series(False, index=clips.index))
    if fresh_starts.nunique(dropna=False) != 1:
        raise ValueError("Clips were replayed with different fresh-start settings")
    decoder = 'Motion cycles + fresh starts' if fresh_starts.iloc[0] else 'Motion-cycle recovery'
    if 'fast_rep_cadence_frames' in clips:
        if clips.fast_rep_cadence_frames.isna().any():
            raise ValueError("Missing cadence settings for some clips")
        decoder = 'Waveform + cadence recovery'
    render(summary, len(clips), output / 'holdout_kpis.png', labels, six, decoder)
    print(export.to_string(float_format=lambda value: f'{value:.2f}'))
    f1 = 2 * summary['TP'] / (2 * summary['TP'] + summary['FN'] + summary['FP'])
    print('Pooled overlap F1', round(100 * f1.iloc[0], 3))
    print('Exercise macro overlap F1', round(100 * f1[~f1.index.str.startswith('Overall')].mean(), 3))
    print('Font', matplotlib.rcParams['font.family'])
    print(output.resolve())


if __name__ == '__main__':
    main()
