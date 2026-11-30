"""Render the leg-raise diagnostic figure from the trial's per-rep results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib import patheffects

from leg_raise_trial import RAW, WORK, WristModel, clips, replay_clip
from render import configure_font, plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    folder = parser.parse_args().results
    font = configure_font()
    torch.set_num_threads(1)
    reps = pd.read_csv(folder / 'reps.csv')
    q = pd.qcut(reps.gyro_rms, 4, labels=False)
    rates = reps.groupby(q)[['matched', 'periodic_match', 'amplified_match']].mean() * 100
    colors = ['#425971', '#147368', '#ba6d36']
    labels = ['Original', 'Gain + periodicity', 'Gain alone']
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 3.8),
                                     gridspec_kw={'width_ratios': [1, 1.22]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.23, top=.81, wspace=.27)
    fig.suptitle('Leg-raise detection from weak wrist motion', x=.025, y=.99, ha='left',
                 weight='bold', color='#142437', fontsize=18)
    for i, (col, color, label) in enumerate(zip(rates, colors, labels)):
        left.bar(np.arange(4) + (i-1)*.24, rates[col], width=.22, color=color, label=label)
    left.set(ylim=(0, 100), ylabel='Labeled reps detected (%)', xlabel='Wrist rotation during each rep',
             xticks=range(4), xticklabels=['Lowest', '2nd quarter', '3rd quarter', 'Highest'])
    left.set_title('343 labeled reps per motion quartile', loc='left', fontsize=12)
    left.set_axisbelow(True)
    left.grid(axis='y', color='#dce4e7', linewidth=.6)
    left.legend(loc='upper left', frameon=False, fontsize=9)

    # Example of an entirely missed baseline clip. Select its five-rep excerpt
    # with the most periodicity-confirmed matches, breaking ties by time.
    session = '20260615_LRFVDQTQKJMW'
    device = 'right_wrist'
    clip = reps[(reps.session == session) & (reps.wrist == device)].sort_values('start')
    idx = clip.periodic_match.rolling(5).sum().to_numpy()[4:].argmax()
    group = clip.iloc[idx:idx+5]
    start, stop = int(group.start.min())-8, int(group.end.max())+10
    _, _, t, x, _ = next(row for row in clips(RAW / session) if row[:2] == (device, 'leg_raise'))
    assert np.all(np.diff(t[start:stop]) == 40)
    path = WORK / 'holdouts' / 'fold_3' / 'leg_raise' / 'leg_raise'
    model = WristModel(path, 'cpu', decoder_path=path / 'cadence_decoder.json')
    events, _ = replay_clip(model, t, x, controls=False)
    time = np.arange(stop-start) / 25
    gyro = np.linalg.norm(x[start:stop, 3:6], axis=1)
    right.plot(time, gyro, color='#384d60', linewidth=1.25)
    right.set(xlim=(-.92, time[-1]), ylim=(0, 1.55 * gyro.max()), xlabel='Time in excerpt (s)',
              ylabel='Wrist angular speed (rad/s)')
    right.set_xticks(np.arange(0, time[-1]+.01, 1))
    right.set_title('Fold 3, right wrist, five consecutive leg raises', loc='left', fontsize=12)
    # Each track shows intervals, including the gaps between adjacent reps.
    for row, intervals, color, label in [
        (.96, list(group.to_dict('records')), '#69788a', 'Label'),
        (.84, events['baseline'], colors[0], 'Original (0)'),
        (.72, events['periodic'], colors[1], 'Recovered')
    ]:
        right.text(.012, row, label, transform=right.transAxes, va='center', ha='left',
                   fontsize=8.2, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=.4))
        for e in intervals:
            a, b = max(start, e['start']), min(stop-1, e['end'])
            if b <= a:
                continue
            right.plot([(a-start)/25, (b-start)/25], [row]*2, lw=4.5, color=color,
                       solid_capstyle='butt', transform=right.get_xaxis_transform(),
                       path_effects=([patheffects.SimpleLineShadow(offset=(0,-1), alpha=.14),
                                      patheffects.Normal()] if label == 'Recovered' else []))
            right.plot((a-start)/25, row, marker='|', color='white', markersize=6,
                       transform=right.get_xaxis_transform(), linewidth=0)
    for ax in (left, right):
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#85919b')
        ax.tick_params(length=3, labelsize=9)
    fig.text(.025, .02, '38 held-out wrist clips   ·   1,372 labeled reps   ·   Participant folds 1, 3 and 4',
             fontsize=10, color='#43566a')
    fig.savefig(folder / 'leg_raise_diagnosis.png', dpi=180)
    plt.close(fig)
    print(f'Rendered with {font}.')


if __name__ == '__main__':
    main()
