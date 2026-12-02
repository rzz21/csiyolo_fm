"""Partition protocol invariants on channels sharing UE positions."""
import copy
import unittest
from multipath.data.storage import assign_splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=f's/bs{bs}/ue{u}', scenario='s', user_id=u, rx=[float(u), 0, 0])
                     for u in range(100) for bs in (1, 2)]

    def test_random_counts_reproducibility_and_independent_channels(self):
        a, b = copy.deepcopy(self.rows), list(reversed(copy.deepcopy(self.rows)))
        info = assign_splits(a, 'random', (.8, .1, .1), 42, 2.5)
        assign_splits(b, 'random', (.8, .1, .1), 42, 0)
        mapping = lambda rows: {m['id']: m['split'] for m in rows}
        self.assertEqual(mapping(a), mapping(b))
        self.assertEqual([sum(m['split'] == x for m in a) for x in ('train', 'val', 'test', 'gap')], [160, 20, 20, 0])
        self.assertEqual(info['gap_m_effective'], 0)
        self.assertTrue(any(a[2*i]['split'] != a[2*i+1]['split'] for i in range(100)))
        assign_splits(b, 'random', (.8, .1, .1), 43, 0)
        self.assertNotEqual(mapping(a), mapping(b))

    def test_spatial_regions_and_buffer(self):
        info = assign_splits(self.rows, 'spatial', (.7, .15, .15), 42, 2.5)
        self.assertTrue(any(m['split'] == 'gap' for m in self.rows))
        for i in range(100):
            self.assertEqual(self.rows[2*i]['split'], self.rows[2*i+1]['split'])
        ranges = [[m['rx'][0] for m in self.rows if m['split'] == x] for x in ('train', 'val', 'test')]
        self.assertLess(max(ranges[0]), min(ranges[1]))
        self.assertLess(max(ranges[1]), min(ranges[2]))
        self.assertEqual(info['regions']['s']['boundaries'], [69.3, 84.14999999999999])

    def test_invalid_protocol_and_duplicate_ids(self):
        for mode, ratios in [('typo', (.8, .1, .1)), ('random', (.8, .2, .1)), ('spatial', (.8, .2, 0))]:
            with self.assertRaises(ValueError):
                assign_splits(self.rows, mode, ratios)
        with self.assertRaises(ValueError):
            assign_splits([self.rows[0], self.rows[0]], 'random')
