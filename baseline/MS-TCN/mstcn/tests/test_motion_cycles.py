import unittest

import numpy as np

from baseline.mstcn.constants import DT_MS
from baseline.mstcn.decode import DecoderConfig, RepDecoder, decode_sequence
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

    def test_fresh_start_requires_a_second_cycle_and_matches_streaming(self):
        t = self.t[:135]
        phase = 2 * np.pi * (np.arange(len(t)) - 10) / 20
        zero = np.zeros_like(phase)
        x = np.column_stack((np.cos(phase), zero, 9.8 + zero, zero, np.sin(phase), zero))
        scores = np.zeros((len(t), 4))
        # Only the first and last complete peaks have an accepted learned start.
        scores[[30, 110]] = [.95, 20, 1., 0.]
        scores[[50, 70, 90, 130]] = [.95, 40, 0., 1.]
        scores[134] = [.95, 20, 1., 0.]  # unconfirmed at EOF
        valid = np.ones(len(t), bool)
        station = self.station[:len(t)]
        config = DecoderConfig()

        def decode(raw, c=config):
            return decode_sequence(t, station, scores, valid, c, wrist_sensors=raw)['repetitions']

        expected = decode(x)
        self.assertEqual([r['end_ms'] // DT_MS for r in expected], [30, 50, 70, 90, 110, 130])
        self.assertEqual([r.get('source', 'learned') for r in expected],
                         ['learned', 'fresh_start', 'fresh_start', 'fresh_start', 'learned', 'fresh_start'])
        self.assertTrue(all(r['reported_at_ms'] - r['end_ms'] == 2 * DT_MS for r in expected))
        self.assertTrue(all(a['end_ms'] <= b['start_ms'] for a, b in zip(expected, expected[1:])))
        self.assertEqual([r['end_ms'] // DT_MS for r in decode(x, DecoderConfig(recover_fast_reps=False))],
                         [30, 110])
        for size in (1, 13):
            neural = RepDecoder(config)
            recovery = MotionCycleRecovery(config.station_threshold, config)
            actual = []
            for first in range(0, len(t), size):
                chunk = slice(first, first + size)
                events = [r for clock, p, q in zip(t[chunk], station[chunk], scores[chunk])
                          for r in neural.step(clock, p, q)]
                actual.extend(recovery.process(t[chunk], x[chunk], station[chunk], events, scores[chunk, 0]))
            self.assertEqual(actual, expected)

        one_direction = x.copy()
        one_direction[:, 4] += 2
        self.assertFalse(any(r.get('source') == 'fresh_start' for r in decode(one_direction)))
        wrong_shape = x.copy()
        wrong_shape[31:51, 0] *= -1
        self.assertNotIn(t[50], [r['end_ms'] for r in decode(wrong_shape)])
        valid[39] = False
        self.assertEqual([r['end_ms'] // DT_MS for r in decode(x)], [30, 110, 130])
