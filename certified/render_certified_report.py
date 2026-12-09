#!/usr/bin/env python3
"""Mechanical full-cell tables and compact integration fragments from saved rows."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

NAMES={'gold':'Certified gold','fixed_family':'Fixed family','fixed_cheap':'Fixed cheap',
       'fixed_medium':'Fixed medium','fixed_deep':'Fixed deep','shared':'Shared controller',
       'no_transfer':'No transfer','no_weak_retention':'No weak retention',
       'covariance_rectifier':'Covariance rectifier'}


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            w.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def render(source,output):
    output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((source/'summary.json').read_text())
    cfg=json.loads((source/'config.json').read_text())
    write_csv(output/'certified_complete_cells.csv',summary['cells'])
    write_csv(output/'certified_paired_comparisons.csv',summary['paired_comparisons'])
    write_csv(output/'certified_whole_run_coverage.csv',summary['whole_run_coverage'])
    cells={(r['task'],r['epsilon'],r['epoch'],r['policy']):r for r in summary['cells']}
    condition=[(t,e) for t in cfg['tasks'] for e in cfg['radii']]
    tables=[]
    for epoch in (0,1):
        lines=[r'\begin{table}[t]',r'\centering\scriptsize',
          r'\caption{Requested-radius outcomes at epoch '+str(epoch+1)+r'. Each cell is successful certifications/worlds; mean actual cumulative tariff as a percentage of trusted census, over all worlds. Failure spending is retained and is not interpreted as a saving. Caps are '+('25' if epoch==0 else '50')+r'\%.}',
          r'\label{tab:certified-epoch-'+str(epoch+1)+'}',
          r'\begin{tabular}{lrrrrrr}',r'\toprule',
          r'Policy & C .05 & C .10 & C .20 & F .05 & F .10 & F .20 \\',r'\midrule']
        for policy in cfg['policies']:
            values=[]
            for task,epsilon in condition:
                r=cells[task,epsilon,epoch,policy]
                values.append(f"{r['successes']}/{r['worlds']}; {100*r['mean_actual_cost_fraction']:.2f}")
            lines.append(NAMES[policy]+' & '+' & '.join(values)+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        text='\n'.join(lines)+'\n'
        (output/f'certified_epoch_{epoch+1}.tex').write_text(text)
        tables.append(text)
    methods=cfg['policies'];runtime=[]
    for policy in methods:
        for epoch in (0,1):
            use=[r for r in summary['cells'] if r['policy']==policy and r['epoch']==epoch]
            runtime.append({'policy':policy,'epoch':epoch,'mean_policy_cpu_seconds':sum(r['mean_cpu_seconds'] for r in use)/len(use),
                'mean_logical_payload_bytes':sum(r['mean_logical_payload_bytes'] for r in use)/len(use),
                'planned_rectifier_selections':sum(r['planned_rectifier_selections'] for r in use),
                'executed_rectifier_productions':sum(r['executed_rectifier_productions'] for r in use)})
    write_csv(output/'certified_resources.csv',runtime)
    worldcount=summary['complete_worlds']
    misses=sum(r['worlds_with_any_certificate_miss'] for r in summary['whole_run_coverage'])
    report=['# Certified expenditure-to-radius results',
        f"The complete evaluation retains {worldcount} independent worlds, {len(summary['cells'])} task/radius/epoch/policy cells, and {summary['rows']} requested decisions. The confirmation namespace, protocol and source closure were fixed before these worlds were generated.",
        f"There are {misses} policy/task/radius world-events with a returned certificate violation. These are dependent, overlapping events across methods and tasks; this count is a diagnostic, not an estimate of a 100% guarantee.",
        'All costs below are actual cumulative expenditure over all worlds. Read the success count first: spending less after failing to certify does not establish resource efficiency. Paired cost contrasts on jointly successful worlds are descriptive conditional comparisons and appear in the complete CSV.']
    for epoch in (0,1):
        report += [f'## Epoch {epoch+1}',
            '| Policy | Coarse .05 | Coarse .10 | Coarse .20 | Fine .05 | Fine .10 | Fine .20 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for policy in methods:
            vals=[]
            for task,eps in condition:
                r=cells[task,eps,epoch,policy]
                vals.append(f"{r['successes']}/{r['worlds']}; {100*r['mean_actual_cost_fraction']:.2f}%")
            report.append('| '+NAMES[policy]+' | '+' | '.join(vals)+' |')
    report += ['## Interpretation boundaries',
        'The shared policy implements a restricted cost-to-prespecified-radius decision with a bounded paid audit rule. It does not solve the full Bellman problem. The covariance rectifier is a funded finite-pool multi-proxy comparator; its learned covariance proposes powers, while the same channel-confidence assumptions certify its final streams. It is not an unqualified MultiPPI replication.',
        'The finite-policy analogue uses the particular zero-defect, SRS, second-moment/Markov certificate library. Its census gaps are not a fundamental separation between all certification and worldwise risk: exact risk evaluation can certify the LP policies. The complete analogue results retain every conservative gap.',
        'Logical payloads describe the serialized simulated interface, not a deployed network. CPU costs exclude common world generation and decoder-cache setup, which are recorded separately. There are no test predictions in this study.']
    (output/'CERTIFIED_RESULTS.md').write_text('\n\n'.join(report)+'\n')
    text=r'''\subsection{Expenditure to a requested moment radius}
\label{sec:revision-certified-results}
The prospective evaluation retains all '''+str(worldcount)+r''' worlds, both tasks, three requested radii, nine policies and two epochs. Tables~\ref{tab:certified-epoch-1}--\ref{tab:certified-epoch-2} report successful certifications before actual cumulative expenditure. Infeasible branches retain their paid audit costs and are not classified as inexpensive successful estimates. The pointwise whole-world bootstrap contrasts and complete resource records accompany the tables; costs conditional on joint success describe that selected subset, rather than an unconditional saving.

'''+tables[0]+'\n'+tables[1]+r'''
The executed policies return at most one fresh estimate per epoch. The whole-run allowance is 0.05, with 0.01 allocated to channel confidence and 0.02 to each fresh moment; pure gold instead uses 0.025 per moment. The returned-certificate diagnostic recorded '''+str(misses)+r''' violations across the overlapping policy/task/radius world-events. This observation does not replace the conditional finite-dictionary guarantee or establish an empirical coverage probability of one.

The restricted finite-policy analogue selects essential trusted censuses in all seven predefined configurations. Its costs are 10, 10, 20, 20, 10, 10 and 30, compared with common-policy optima 8, 5.5, 15.555556, 7.967480, 5.555556, 6.666667 and 17.333333. Ratios range from 1.25 to 2.5102. These adverse gaps expose the zero-defect single-source library and second-moment/Markov certificate restriction. General moment certification is not intrinsically narrower than worldwise risk: the LP policies can be certified by exact risk evaluation. Biased interval centers and randomized risk-budgeted actions can improve these small problems, but are absent from this executable terminal library.
'''
    (output/'revision_certified_results.tex').write_text(text)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    render(args.input,args.output)
