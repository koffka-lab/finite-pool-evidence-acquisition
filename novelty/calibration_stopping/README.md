# Matched calibration stopping experiment

## Reproduce the saved results without new acquisitions

From this directory, run this single command with a **new output directory**:

```sh
PYTHONDONTWRITEBYTECODE=1 python reproduce_saved.py --output ./replayed_results
```

It recomputes all six outcome cells, paired bootstrap intervals, exact binomial
uncertainty and resource summaries from the 64 saved world summaries. It writes
`summary.json`, `all_rows.json`, `comparison.csv` and `REPLAY_AUDIT.json` to the
new directory. The audit verifies the frozen source closure, complete world
set and exact agreement with the saved scientific summary. It performs no new
acquisitions and never overwrites the completed confirmation records.

To regenerate all 64 worlds and 768 policy executions from the frozen seeds in
a **separate empty copy**, use the distinct command below. It takes about
6.5 summed CPU minutes and 3.3 wall minutes with two workers on the recorded
machine; timing will vary by machine. It also audits the regenerated ledgers.

```sh
PYTHONDONTWRITEBYTECODE=1 python reproduce_confirmation.py --output ./fresh_confirmation_copy --workers 2
```

The existing development and freeze commands below document how the study was
originally conducted. Do not rerun development or freeze over the completed
artifacts to reproduce the published result.

This experiment asks whether the existing adaptive calibration stopping rule
adds value over a development-tuned calibration budget when the two policies
have the same semantic model, information-ranking rule, acquisition prices,
certificate, production library and gold fallback.

The adaptive arm imports the existing certified controller without modifying
its source. The fixed-budget arm uses its exact executor bytecode with only a
locally bound calibration planner. It buys at most a fixed number of audits per
client, with the same 64-action ceiling and calibration tariff cap (20% of the
25%-of-census first-epoch cap). It uses the original `choose_audit` function and
stops early if no affordable positive-information action exists. It does not
apply the adaptive arm's two optimistic terminal-cost stopping conditions.
Both arms freeze every production plan before observing production outcomes.

## Development and prospective confirmation

Twelve development worlds compare the adaptive policy and fixed budgets
0, 4, 8, 16, 24, 32, 48 and 64 for each of the unchanged coarse/fine tasks and
requested radii 0.05, 0.10 and 0.20. Each of the six cells independently selects
one fixed budget by the following lexicographic rule: more certified worlds;
smaller mean cap-penalized selection score; smaller mean actual tariff; smaller
budget. The selection score equals actual tariff divided by census tariff on
success, and 0.25 on failure. **This penalty is a development-selection loss,
not money spent.** All candidate outcomes are retained.

The frozen protocol records the entire configuration, six selected budgets,
development-selection checksum, imported source closure, local source hashes,
and runtime versions before any confirmation world is generated. Confirmation
requires a separate authorization naming that protocol hash. The confirmation
namespace contains 64 new worlds and runs both arms on all six cells, first
epoch only. The original failure funding is preserved; it is not redistributed
to favor the shorter evaluation.

Radius 0.10 is identified prospectively as the main mechanism regime because
the preceding, already exposed study showed complete certification and a useful
cost tradeoff there. This motivation is not independent evidence. The new
confirmation outcomes are independent of that study, all six declared cells
remain visible, and no minimum favorable percentage is imposed.

## Outcomes and interpretation

Report the paired success table first: both return, adaptive only, fixed only,
and neither. Report actual acquisition cost, including paid calibration in
failed requests. Report cost differences among jointly successful worlds as
**conditional comparisons**. A cheap failure is not a saving. Exact binomial
intervals describe each return rate and the discordance rate; even 64/64 returns
does not establish a population return probability of one.

The cost analysis uses 20,000 resamples of whole paired worlds. An approximate
95% simultaneous max-standardized interval family covers all estimable
conditional cost contrasts across the six cells. All-world actual-cost contrasts
have a separately labeled six-cell family; they are not interpreted as savings
when return behavior differs. These are bootstrap approximations, not exact
finite-sample family guarantees. A zero-variation contrast receives no inferred
interval of certainty. CPU time, elapsed time and logical payload are separate
from acquisition tariff and the development selection score.

## Records and commands

Each compressed world record includes paid audit/production actions, gold and
weak outcomes, selected plans, certificate quantities, moments, target hashes
and a scientific-record checksum. Raw features are regenerated from the frozen
world seed and imported generator. No large pool arrays are duplicated per
candidate. The summaries retain all outcomes and separate policy computation
from world setup. Stage execution records retain driver wall time.

From this directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python study.py development --limit 1 --workers 1
PYTHONDONTWRITEBYTECODE=1 python study.py development --workers 2
PYTHONDONTWRITEBYTECODE=1 python study.py freeze
# Only after the matching execution_authorization.json is written:
PYTHONDONTWRITEBYTECODE=1 python study.py confirmation --workers 2
PYTHONDONTWRITEBYTECODE=1 python reproduce_saved.py --output ./replayed_results
```

The first command is a resource benchmark using the first development world.
The full development command resumes it without repeating or replacing the
world. Confirmation refuses a partial limit, an absent authorization, a changed
configuration or a changed source hash. Completed scientific records are not
overwritten. The saved-result replay helper reconstructs results in a new
directory without changing the completed confirmation outputs.
