"""Render complete component resources from the unchanged prediction outputs."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((ROOT/'joint_ppssl/reports/policy_resources_and_scores.csv').open()))
lines=[r'\subsection{Independent prediction resources and price sensitivity}',r'\label{sec:novelty-prediction-resources}',
r'Table~\ref{tab:novelty-prediction-components} reports the raw components of the new eighty-world comparison. Tariffs count purchased labels and reports. Method time and logical payload are measured separately. The scenario $J=c+10u+10^{-6}b$ converts them into a common assigned unit; it is not a statement that every component decreases.',
r'\begin{table}[t]',r'\centering\scriptsize\setlength{\tabcolsep}{3pt}',
r'\caption{Complete mean component resources for the independent prediction comparison. Logical MB uses $10^6$ bytes. Method time excludes the common evaluator; all original recorded costs are preserved.}',r'\label{tab:novelty-prediction-components}',r'\begin{tabular}{llrrrr}',r'\toprule',r'Condition & Policy & Tariff & Method seconds & Logical MB & Assigned $J$\\',r'\midrule']
roles={'candidate':'Candidate','empirical_gold':'Gold','joint_PPSSL':'Joint PP-SSL'}
for row in rows:
    if row['selected_role'] not in roles:continue
    p=row['cell_id'].split('_');label=p[0][1:].replace('p','.')+'/'+('C' if p[1]=='coarse' else 'F')+'/'+str(round(100*float(p[2][1:].replace('p','.'))))+r'\%'
    lines.append(label+' & '+roles[row['selected_role']]+' & '+f"{float(row['expenditure']):.2f} & {float(row['complete_process_seconds']):.4f} & {float(row['complete_logical_bytes'])/1e6:.3f} & {float(row['primary_J']):.2f}"+r'\\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
prices=list(csv.DictReader((ROOT/'joint_ppssl/reports/resource_price_sensitivity.csv').open()))
us=sorted({float(z['process_second_price']) for z in prices});bs=sorted({float(z['logical_byte_price']) for z in prices})
lines += [r'\begin{table}[t]',r'\centering\small',r'\caption{Number of the sixteen reference comparisons with lower mean assigned resource cost for the candidate as the time and byte prices vary. All underlying cell-level differences remain in the saved CSV. These are descriptive price scenarios, not additional statistical tests.}',r'\label{tab:novelty-prediction-prices}',r'\begin{tabular}{rrrr}',r'\toprule',r'Time price & Byte price 0 & Byte price $10^{-6}$ & Byte price $10^{-4}$\\',r'\midrule']
for u in us:
    n=[sum(float(z['mean_cost_difference'])<0 for z in prices if float(z['process_second_price'])==u and float(z['logical_byte_price'])==b) for b in bs]
    lines.append(f'{u:g} & '+' & '.join(str(x)+'/16' for x in n)+r'\\')
lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
p=ROOT/'manuscript/supplement_sections/novelty_prediction_resource_detail.tex';p.write_text('\n'.join(lines)+'\n')
print('Rendered 24 component rows and five complete price scenarios.')
