"""Original-study equivalence, fresh request replay and tampering checks."""
import csv
import gzip
import json
import unittest

import analyse
import run
import verification


def unpack(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


class TestLabel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run.study.init()
        cls.data, _ = run.pools()
        cls.key = next(iter(cls.data))
        cls.X, cls.D = cls.data[cls.key]

    def test_old_seed_matches_all_archives(self):
        """Original outputs used for testing only, never included in new summaries."""
        rows = run.evaluate(run.study.START, self.key, self.X, self.D)
        table = {(row["method"], row["cap"]):row for row in rows}
        checked = set()

        def compare(m, c, calls, pred, h):
            r = table[m,c]
            self.assertEqual(json.loads(r["calls"]), calls)
            self.assertEqual(r["pred_bits"], run.bits(pred))
            self.assertEqual(r["paid_hash"], h)
            checked.add((m,c))

        for r in unpack(run.BASE/"recorded/records/draw_00.jsonl.gz"):
            if r["kind"]=="labeling" and tuple(r[k] for k in analyse.PANEL)==self.key:
                compare(r["method"], r["cap"], r["calls"], r["pred"], r["paid_hash"])
        for r in unpack(run.BASE/"venues/tkde/records/draw_00.jsonl.gz"):
            if tuple(r["panel"])==self.key:
                compare(r["arm"], r["cap"], r["calls"], r["pred"], r["paid_hash"])
        for r in unpack(run.BASE/"venues/tkdd/results/draws_00.jsonl.gz"):
            if r["seed"]==run.study.START and tuple(r[k] for k in analyse.PANEL)==self.key:
                for m, pred in zip(run.tkdd.ARMS,r["pred"],strict=True):
                    compare(m,r["cap"],r["calls"],pred,r["hash"])
        self.assertEqual(len(checked),27)

    def test_fresh_uncached_replay(self):
        """Replay all 27 outcomes of one fresh panel without any fit caching."""
        rows = run.evaluate(run.FIRST,self.key,self.X,self.D,cached=False)
        with gzip.open(run.HERE/"records/requests_00.csv.gz","rt") as f:
            records = list(csv.DictReader(f))[:27]
        self.assertEqual([{k:str(v) for k,v in row.items()} for row in rows],records)

    def test_tampering(self):
        frame = analyse.pd.read_csv(run.HERE/"records/requests_00.csv.gz",nrows=27,
            dtype={"pred_bits":str,"accepted_bits":str})
        for row in frame.itertuples(index=False):
            seen = analyse.check_row(row,self.D)
            with self.assertRaises(ValueError):
                analyse.check_row(row._replace(paid_hash=""),self.D)
            with self.assertRaises(ValueError):
                analyse.check_row(row._replace(spent=row.spent+1),self.D)
            with self.assertRaises(ValueError):
                analyse.check_row(row._replace(errors=row.errors+1),self.D)
            known = {int(j):float(self.D[j,0]) for j in run.np.flatnonzero(seen[:,0])}
            estimate = row.predicted_errors/run.N
            perm = run.np.random.default_rng([row.seed,907152]).permutation(run.N)
            buy, paid, _ = run.acquire_oracle(self.D,verification.CAP-row.spent)
            original = verification.locked_audit(estimate,known,row.spent,buy,perm)
            replay = analyse.audit(estimate,seen,row.spent,self.D,row.seed,5)
            self.assertEqual(original["results"],replay)
            self.assertFalse((paid & seen).any())

    def test_interval_grid(self):
        frame = analyse.pd.read_csv(run.HERE/"analysis/contrasts.csv")
        self.assertEqual(len(frame),108)
        self.assertTrue((frame.seeds==run.DRAWS).all())
        for cap in run.FRACTIONS:
            part = frame[frame.cap==cap]
            actual = {frozenset(x) for x in zip(part.method,part.reference)}
            self.assertEqual(len(actual),36)
            self.assertEqual(set().union(*actual),set(run.ARMS))


if __name__=="__main__":
    unittest.main()
