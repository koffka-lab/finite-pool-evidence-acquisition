"""Regenerate the supplement's incident-label table from the verified aggregates."""
import argparse
import csv
from pathlib import Path

NAMES = dict(label_uniform="Uniform + logistic", uncertainty_verify="Uncertainty",
             calm_ts="CALM-TS", salient="SALIENT", chase="CHASe", local_margin="Local margin",
             fusion="Dual-view fusion", public="Public view", proxy="Proxy view")
CAPS = (.25, .40, .60)


def read(path):
    with path.open(newline="") as fp:
        yield from csv.DictReader(fp)


def render(folder):
    error = {(r["method"],float(r["cap"])):float(r["error_pct"])
             for r in read(folder/"summary.csv")}
    counts = {(r["method"],float(r["cap"]),int(r["looks"])):int(r["returns"])
              for r in read(folder/"certificates.csv") if float(r["epsilon"])==.1}
    lines = [r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Incident labeling on 64 new acquisition draws. Error is the
percentage of all 146 decisions still wrong after completion. Each
return count is out of 768 requests at radius 0.10. The first number
uses five looks and the second uses one final look.}
\label{ext:label-table}
\begin{tabular}{@{}lrrrccc@{}}
\toprule
& \multicolumn{3}{c}{Error (\%)} & \multicolumn{3}{c}{Returns (five/one)}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & 25\% & 40\% & 60\% & 25\% & 40\% & 60\%\\
\midrule"""]
    for k,name in NAMES.items():
        row = [name] + [f"{error[k,c]:.2f}" for c in CAPS]
        row.extend(f"{counts[k,c,5]}/{counts[k,c,1]}" for c in CAPS)
        lines.append(" & ".join(row)+r"\\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\end{table}"])
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis",type=Path)
    print(render(p.parse_args().analysis),end="")
