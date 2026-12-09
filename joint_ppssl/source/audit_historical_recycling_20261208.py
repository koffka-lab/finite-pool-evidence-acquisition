"""Independent saved-record invariants for new synthetic development/confirmation."""
from __future__ import annotations
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--study',default='kais_historical_recycling_development_20261208');args=pa.parse_args()
    out=ROOT/'results'/args.study;cfg=json.loads((out/'config.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
    cp=ROOT/'designs'/f'{args.study}.json';lock=digest(cp)
    if not manifest['complete'] or lock!=manifest['configuration_sha256']:raise ValueError('Incomplete or mismatched study')
    checks=0;banks={};unique_policies=set();max_tariff_error=0.;max_cost_error=0.;max_mass_error=0.
    for path in sorted((out/'banks').glob('*.json.gz')):
        b=json.loads(gzip.decompress(path.read_bytes()));assert b['configuration_sha256']==lock;checks+=1
        tariff=sum(float(x['price']) for x in b['ledger']);error=abs(tariff-b['resources']['total_cost']);max_tariff_error=max(max_tariff_error,error);assert error<1e-7;checks+=1
        labelsets=[set() for _ in range(8)]
        for e in b['ledger']:
            if e['operation']=='gold':labelsets[e['client']].update(e['new_ids'])
        assert sum(len(x) for x in labelsets)==b['resources']['new_gold_labels'];checks+=1
        whole=sum(float(c['budget'])/b['recipe']['budget_fraction'] for c in b['acquisition']['bank']['clients']) if b['recipe']['method']['policy']=='ppssl_safe' else b['acquisition']['budget']/b['recipe']['budget_fraction']
        assert tariff<=whole*b['recipe']['budget_fraction']+1e-7;checks+=1
        assert b['prefix']['process_seconds']>=0 and b['prefix']['logical_bytes']>=b['resources']['serialized_bytes'];checks+=1
        banks[str(path.relative_to(ROOT))]=(b,digest(path))
    rows=[]
    for path in sorted((out/'trajectories').glob('*.json.gz')):
        r=json.loads(gzip.decompress(path.read_bytes()));assert r['configuration_sha256']==lock;checks+=1
        b,bd=banks[r['bank_path']];assert bd==r['bank_sha256'];checks+=1
        array=path.with_suffix('').with_suffix('.npz');assert digest(array)==r['array_sha256'];checks+=1
        initial=r['summaries'][0];seed=int(initial['seed']);assert seed in cfg['seeds'];checks+=1
        expected=cfg['round_grid'] if cfg['frozen_development'] else [b['recipe']['selected_rounds']]
        assert [int(x['rounds']) for x in r['summaries']]==expected;checks+=1
        with np.load(array) as z:
            for row in r['summaries']:
                W=z[f"W_{row['rounds']}"];classes=12 if row['ontology']=='fine' else 4
                assert W.shape==(classes,32) and np.isfinite(W).all();checks+=1
                assert row['complete_process_seconds']>=b['prefix']['process_seconds'] and row['complete_elapsed_seconds']>=b['prefix']['elapsed_seconds'];checks+=1
                expectedJ=row['expenditure']+10*row['complete_process_seconds']+1e-6*row['complete_logical_bytes'];err=abs(expectedJ-row['primary_J']);max_cost_error=max(max_cost_error,err);assert err<1e-8;checks+=1
                assert abs(row['expenditure']-b['resources']['total_cost'])<1e-7;checks+=1
                unique_policies.add((row['seed'],row['recipe_id'],row['multiplier'],row['rounds']));rows.append(row)
        if b['recipe']['candidate']:
            for d in r['operator']['clients']:
                N=int(d['original_N']);m=int(d['pilot_size']);nominal=int(np.floor(b['recipe']['budget_fraction']*N+1e-12));g=np.clip(float(r['operator']['multiplier'])*m*(N-nominal)/((N-m)*nominal),0,1)
                assert abs(g-d['gamma'])<1e-14;checks+=1
                assert d['initial_pilot_ids']==b['acquisition']['pilot']['all_paid_pilot_ids'][d['client']];checks+=1
                max_mass_error=max(max_mass_error,abs(d['prediction_weight_sum']-d['original_p']));assert abs(d['prediction_weight_sum']-d['original_p'])<1e-10;checks+=1
            assert r['operator']['pilot_control_orthogonality_claim'] is False;checks+=1
    assert len(rows)==len(unique_policies)==cfg['expected_checkpoint_rows'];checks+=1
    assert len(banks)==cfg['expected_banks'];checks+=1
    raw=json.loads((out/'all_rows.json').read_text());assert len(raw)==len(rows);checks+=1
    report={'study':args.study,'checks':checks,'failed':0,'banks':len(banks),'checkpoint_rows':len(rows),
        'max_tariff_reconciliation_error':max_tariff_error,'max_scalar_cost_reconciliation_error':max_cost_error,
        'max_client_mass_error':max_mass_error,'configuration_sha256':lock,
        'scope':'Independent hashes,ledger sums,pilot provenance,public gamma,original client masses,model arrays,complete cost arithmetic and exact locked study roster. Does not replace mathematical proof or validate prediction generalization.'}
    p=ROOT/'verification'/f'{args.study}_saved_audit.json';p.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
