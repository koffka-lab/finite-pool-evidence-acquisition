"""Checks for the split, the private retrieval service, shocks and planner parity."""
import unittest

from digits import (C, DESIGN, N, Provider, core, corpus, keep, menu, np,
                    request, shocks, split, summarize)


class DigitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xs, cls.ys, cls.private, cls.info = corpus()
        cls.deck = menu('base')
        cls.seed = DESIGN['seed_first']

    def test_partition(self):
        self.assertEqual([len(a) for a in split()], [317, 200, 640, 640])
        np.testing.assert_array_equal(np.sort(np.concatenate(split())), np.arange(1797))
        self.assertLessEqual(max(np.linalg.norm(x,axis=1).max() for x in self.xs), 1.)

    def test_dictionary_uses_pilot_only(self):
        mismatch = np.asarray(self.info['pilot_mismatch'])
        replacement = .01+.99*mismatch/np.array([.8,.9,.9,.9])
        rate = np.round(replacement*20)/20
        np.testing.assert_array_equal(rate, self.deck.manifest['uniform_replacement_probabilities'])

    def test_private_output_has_no_evaluation_label_input(self):
        other = tuple((y+3)%10 for y in self.ys)
        s, t = (Provider(self.deck, self.xs, y, self.private, 'learned', self.seed)
                for y in (self.ys, other))
        for i in range(2):
            for a in range(4):
                for _ in range(2):
                    ids = np.arange(640)
                    np.testing.assert_array_equal(s.tools(i, ids, a).outcomes,
                                                  t.tools(i, ids, a).outcomes)
        self.assertNotEqual(s.gold(0, [1])[0], t.gold(0, [1])[0])

    def test_sharing_and_repeat_indices(self):
        def draw(mode, i=0, a=1, repeat=0):
            return shocks(self.seed, mode, i, a, repeat, np.arange(640))
        np.testing.assert_array_equal(draw('case'), draw('case', a=3, repeat=7))
        np.testing.assert_array_equal(draw('batch'), draw('batch', i=1, a=3))
        self.assertEqual(len(np.unique(draw('batch'),axis=0)), 1)
        self.assertFalse(np.array_equal(draw('batch'), draw('batch',repeat=1)))
        self.assertFalse(np.array_equal(draw('matched'), draw('matched',repeat=1)))
        self.assertFalse(np.array_equal(draw('matched'), draw('matched',a=2)))

    def test_native_replay_first_learned_draw(self):
        cache = core.CorrectionCache(self.deck, C)
        target = sum(C[:,y] @ x/N for x,y in zip(self.xs,self.ys))
        for arm in ('adaptive','fixed'):
            def replay(fast):
                store = Provider(self.deck, self.xs, self.ys, self.private, 'learned', self.seed)
                record = request('native', arm, store, cache, .5, self.seed, fast=fast)
                row = summarize(record, target, {}, .5, self.seed)
                return keep(record, row)
            self.assertEqual(replay(False), replay(True))


if __name__ == '__main__':
    unittest.main()
