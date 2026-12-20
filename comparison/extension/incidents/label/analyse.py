"""Verify the recorded purchases, regenerate independent audits and paired contrasts."""
import argparse
import io
import itertools
import json
from pathlib import Path
import sys

from run import (ARMS, BASE, C, DRAWS, FRACTIONS, HERE, N, PILOT, SEEDS,
                 acquire_oracle, bits, digest, np, pools, study)
sys.path.insert(0, str(HERE.parent / "est"))
from audit import CAP, EPS, audit
from stats import BOOTSTRAP, REPS, intervals, save
import pandas as pd


GROUP = ["cap", "method"]
PANEL = ["task", "view", "bank"]
ID = ["seed", *PANEL, *GROUP]
ANCHOR = "uncertainty_verify"
CHUNK = 16


def decode(s):
    """Restore exactly 146 row indicators, including leading zeros."""
    v = np.unpackbits(np.frombuffer(bytes.fromhex(s), dtype=np.uint8))[:N]
    if bits(v) != s or len(v)!=N:
        raise ValueError("Malformed bit string")
    return v.astype(bool)


def check_row(row, D):
    """Validate charges, hidden outcomes and selective dispositions from purchases."""
    rng = np.random.default_rng(row.seed)
    pilot = rng.choice(N, PILOT, replace=False)
    B = int(N * C[0] * row.cap)
    buy, seen, trace = acquire_oracle(D, B)
    saved = json.loads(row.calls)
    n = 0
    for ids, src in saved:
        n += len(ids)*len(src)
        buy(ids, src)
    gold = seen[:,0]
    pred = decode(row.pred_bits)
    wrong = pred != D[:,0]
    counts = [row.gold, row.proxy1, row.proxy2, row.proxy3]
    if (trace != saved or n != seen.sum() or not gold[pilot].all() or row.budget != B
            or row.draw_seed != int(rng.integers(2**31)) or counts != seen.sum(0).tolist()
            or seen.sum(0) @ C != row.spent or row.total_with_bank != row.spent + 4600
            or digest(D[seen].tobytes()) != row.paid_hash
            or wrong[gold].any() or wrong.sum() != row.errors
            or pred.sum() != row.predicted_errors or D[:,0].sum() != row.true_errors):
        raise ValueError(f"Inconsistent purchase or score {row.seed}, {row.method}")
    if row.method in ("calm_ts","salient"):
        accepted = decode(row.accepted_bits)
        if ((accepted & gold).any() or accepted.sum() != row.accepted
                or wrong[accepted].sum() != row.wrong_accepted
                or row.gold + row.accepted + row.abstained != N):
            raise ValueError("Inconsistent gate")
    return seen


def check_grid(df, data):
    expected = [(s,*k,c,m) for s in SEEDS for k in data for c in FRACTIONS for m in ARMS]
    if list(df[ID].itertuples(index=False,name=None)) != expected:
        raise ValueError("Missing, duplicate or reordered seed, panel, cap or method")
    dual = df[df.method.isin(["fusion","public","proxy"])]
    if (dual.groupby(ID[:-1]).calls.nunique() != 1).any():
        raise ValueError("Dual-view purchases changed across controls")


def verify(df, data):
    checks = []
    for row in df.itertuples(index=False):
        _, D = data[row.task, row.view, row.bank]
        seen = check_row(row, D)
        estimate = row.predicted_errors/N
        error = abs(estimate - row.true_errors/N)
        for looks in (5,1):
            results = audit(estimate, seen, row.spent, D, row.seed, looks)
            for eps in EPS:
                rec = results[eps]
                if (rec["tariff"] > CAP or rec["tariff"] != row.spent + C[0]*rec["sample"]
                        or rec["success"] != (rec["radius"] <= eps)):
                    raise ArithmeticError("Audit charge or return")
                checks.append((*[getattr(row,k) for k in ID], looks, eps, rec["sample"],
                               rec["observed"], rec["lo"], rec["hi"], rec["tariff"],
                               int(rec["success"]), int(rec["success"] and error > eps+1e-12)))
    return pd.DataFrame(checks,columns=[*ID,"looks","epsilon","sample","observed","lo","hi",
                                        "tariff","success","miss"])


def all_pairs(df, endpoint):
    by_seed = df.groupby(["seed",*GROUP])[endpoint].mean().unstack(GROUP)
    diffs = {}
    for c in FRACTIONS:
        for a,b in itertools.combinations(ARMS,2):
            if a == ANCHOR:
                a,b = b,a
            diffs[c,a,b] = by_seed[c,a] - by_seed[c,b]
    mat = pd.DataFrame(diffs)
    mat.columns.names = ["cap","method","reference"]
    return intervals(mat)


def schedules(checks, endpoint, scale):
    group = ["seed", *GROUP, "epsilon"]
    block = checks.groupby([*group,"looks"])[endpoint].mean().unstack("looks")
    diff = scale*(block[1] - block[5])
    return intervals(diff.unstack(group[1:]))


def summaries(df, a, out):
    df["error_pct"] = 100*df.errors/N
    df["unverified_pct"] = 100*df.errors/(N-df.gold)
    df["signed_pp"] = 100*(df.predicted_errors-df.true_errors)/N
    df["absolute_pp"] = df.signed_pp.abs()
    columns = dict(n=("seed","size"), error_pct=("error_pct","mean"),
                   unverified_pct=("unverified_pct","mean"), spent=("spent","mean"),
                   with_bank=("total_with_bank","mean"), gold=("gold","mean"),
                   bias_pp=("signed_pp","mean"), mae_pp=("absolute_pp","mean"))
    for group, name in ((GROUP,"summary"),(GROUP+PANEL,"by_panel"),(["seed",*GROUP],"by_seed")):
        save(df.groupby(group).agg(**columns).reset_index(),out,name)
    save(all_pairs(df,"error_pct"),out,"contrasts")
    gate = df[df.method.isin(["calm_ts","salient"])].copy()
    gate["closed"] = gate.gate == "insufficient_errors"
    gates = gate.groupby(GROUP).agg(n=("seed","size"), paid=("gold","sum"),
        accepted=("accepted","sum"), wrong=("wrong_accepted","sum"),
        abstained=("abstained","sum"), closed=("closed","sum")).reset_index()
    gates["accepted_error_pct"] = 100*gates.wrong/gates.accepted.replace(0,np.nan)
    gates.loc[gates.method=="salient","closed"] = np.nan
    save(gates,out,"selection")
    audit_group = ["looks", "epsilon", *GROUP]
    records = a.groupby(audit_group).agg(n=("seed","size"),returns=("success","sum"),
                   misses=("miss","sum"),mean_tariff=("tariff","mean"),
                   additional_gold=("sample","mean")).reset_index()
    save(records,out,"certificates")
    for field, scale in (("success",100), ("tariff",1)):
        save(schedules(a,field,scale),out,"one_minus_five_"+field)
    paired = a.pivot(index=[*ID,"epsilon"],columns="looks",values=["success","tariff"])
    matched = pd.DataFrame(index=paired.index)
    matched["only_one"] = (paired["success",1] > paired["success",5]).astype(int)
    matched["only_five"] = (paired["success",5] > paired["success",1]).astype(int)
    joint = (paired["success",1] * paired["success",5]).astype(bool)
    matched["joint"] = joint.astype(int)
    matched["joint_difference"] = (paired["tariff",1]-paired["tariff",5]).where(joint)
    save(matched.groupby([*GROUP,"epsilon"]).agg(only_one=("only_one","sum"),
        only_five=("only_five","sum"),both=("joint","sum"),
        one_minus_five_cost_both=("joint_difference","mean")).reset_index(),out,"matched")
    totals = a.groupby("looks").agg(n=("seed","size"),returns=("success","sum"),
             misses=("miss","sum"),cost=("tariff","mean")).reset_index()
    save(totals,out,"totals")
    print(totals.to_string(index=False))


def load_frame(p):
    return pd.read_csv(p, dtype={"pred_bits":str,"accepted_bits":str})


def precompute(source, suffix, data):
    """Optional concurrent replay. Recheck each input against its final CSV block."""
    import time
    from package import read
    verified = {}
    while len(verified)<DRAWS:
        for stream in (source,suffix):
            path = stream/"requests.csv.gz"
            if not path.exists():
                continue
            header, entries = read(path,open_stream=True)
            for seed in sorted(entries.keys()-verified.keys()):
                frame = load_frame(io.BytesIO(header+entries[seed]))
                verified[seed] = frame, verify(frame,data)
        if len(verified)<DRAWS:
            time.sleep(8)
    return verified


def analyse(records, out, live=None):
    out.mkdir(parents=True,exist_ok=False)
    data, receipt = pools()
    if live:
        import time
        from package import package
        verified = precompute(*live,data)
        while not (live[1]/"timing.json").exists():
            time.sleep(3)
        package(live[0],records,live[1])
    design = json.loads((records/"design.json").read_text())
    if (design["input"] != receipt["archive_sha256"] or design["first"] != SEEDS[0]
            or design["draws"] != DRAWS or design["methods"] != list(ARMS)
            or study.encode(design["recorded"]) != study.encode(study.protocol())):
        raise ValueError("Unexpected acquisition protocol")
    for rel, h in design["source"].items():
        if digest((BASE/rel).read_bytes()) != h:
            raise ValueError("Acquisition source changed: "+rel)
    single = records/"requests.csv.gz"
    paths = [single] if single.exists() else sorted(records.glob("requests_*.csv.gz"))
    df = pd.concat([load_frame(p) for p in paths],
                   ignore_index=True)
    check_grid(df, data)
    audits = []
    for i in range(0,DRAWS,CHUNK):
        chunk = df[df.seed.isin(SEEDS[i:i+CHUNK])]
        if live:
            checks = []
            for seed, subset in chunk.groupby("seed"):
                block, audit_rows = verified[seed]
                pd.testing.assert_frame_equal(subset.reset_index(drop=True),block,check_exact=True)
                checks.append(audit_rows)
            a = pd.concat(checks,ignore_index=True)
        else:
            a = verify(chunk,data)
        save(a,out,f"audit_{i:02d}",compact=True)
        audits.append(a)
    a = pd.concat(audits,ignore_index=True)
    summaries(df,a,out)
    provenance = {str(p.relative_to(BASE)):digest(p.read_bytes()) for p in
                   (Path(__file__),HERE.parent/"est/audit.py",HERE.parent/"est/stats.py",
                    BASE/"recorded/verification.py")}
    checks = dict(acquisitions=len(df), audits=len(a), max_tariff=int(a.tariff.max()),
                  inputs={p.name:digest(p.read_bytes()) for p in paths}, source=provenance,
                  bootstrap_seed=BOOTSTRAP, resamples=REPS)
    (out/"checks.json").write_text(json.dumps(checks,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("records",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--live",nargs=2,type=Path,metavar=("PRIMARY","SUFFIX"))
    args = parser.parse_args()
    analyse(args.records,args.out,args.live)
