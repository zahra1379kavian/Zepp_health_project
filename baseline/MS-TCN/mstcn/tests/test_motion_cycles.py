import unittest

import numpy as np

from baseline.mstcn.constants import DT_MS
from baseline.mstcn.decode import DecoderConfig, decode_sequence
from baseline.mstcn.motion_cycles import MotionCycleRecovery


class MotionCycleTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(731) * DT_MS
        phase = np.arange(len(self.t)) * 2 * np.pi / 47
        angle = .8 * (1 - np.cos(phase))
        zero = np.zeros_like(angle)
        self.x = np.column_stack((np.sin(angle), zero, np.cos(angle), zero, np.sin(phase), zero)).astype('f4')
        self.station = np.tile([.1, .9], (len(phase), 1))

    def test_station_and_waveform_confirmation_match_across_chunks(self):
        for station, first_end in [(self.station, 71), (self.station[:, ::-1], 118)]:
            expected = MotionCycleRecovery().process(self.t, self.x, station, [])
            self.assertEqual(expected[0]['end_ms'], self.t[first_end])
            self.assertTrue(all(e['reported_at_ms'] == e['end_ms'] + 3 * DT_MS for e in expected))
            for size in (1, 17):
                recovery = MotionCycleRecovery()
                actual = []
                for i in range(0, len(self.t), size):
                    chunk = slice(i, i+size)
                    actual.extend(recovery.process(self.t[chunk], self.x[chunk], station[chunk], []))
                self.assertEqual(actual, expected)

    def test_learned_event_wins_emission_tie_and_gap_resets_templates(self):
        first = MotionCycleRecovery().process(self.t, self.x, self.station, [])[0]
        neural = dict(first, source='learned')
        result = MotionCycleRecovery().process(self.t, self.x, self.station, [neural])
        self.assertEqual(result[0], neural)
        self.assertTrue(all(b['start_ms'] >= a['end_ms'] for a, b in zip(result, result[1:])))

        t = self.t.copy()
        t[300:] += 800
        scores = np.zeros((len(t), 4))
        valid = np.ones(len(t), bool)
        valid[80:95] = False
        station = self.station[:, ::-1]
        actual = decode_sequence(t, station, scores, valid, wrist_sensors=self.x)['repetitions']
        expected = []
        for a, b in [(0, 80), (95, 300), (300, len(t))]:
            expected.extend(MotionCycleRecovery().process(t[a:b], self.x[a:b], station[a:b], []))
        self.assertEqual(actual, expected)
        disabled = DecoderConfig(recover_motion_cycles=False)
        self.assertFalse(decode_sequence(t, station, scores, valid, disabled, wrist_sensors=self.x)['repetitions'])
