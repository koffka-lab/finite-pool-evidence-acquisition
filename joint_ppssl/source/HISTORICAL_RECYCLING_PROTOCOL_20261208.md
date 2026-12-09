# Bias-qualified pilot recycling: frozen development revision, 8 December 2026

The stronger historical calibrated paired-gradient acquisition and the newer
exact paired-control acquisition are different estimators. The preceding pilot
recycling stage changed only the latter. This development revision applies a
deterministic pilot mixture to the former, while retaining its correction-bias
qualification. It does not inherit the exact-control orthogonality identity.

For a fixed model and fixed finite population, let P be the gradient mean on
the original uniform 16-label pilot, and let G be the original calibrated
paired-bank gradient. Conditional on the paid preproduction history F, write
E[G|F]=g+b(F). For deterministic public gamma,

    G_gamma = gamma P + (1-gamma) G.
    E[G_gamma-g|F] = gamma(P-g) + (1-gamma)b(F).
    E[G_gamma]-g = (1-gamma) E[b(F)].

The conditional bias bound therefore includes the pilot's sampling error.
Neither exact unbiasedness, orthogonality, guaranteed lower MSE, a persistent
moment certificate nor adaptive-iterate unbiasedness is claimed. Gamma uses
only N=1024, m=16 and the declared cap: multiplier times
m*(N-floor(cap*N))/((N-m)*floor(cap*N)), clipped to [0,1]. Multipliers are
{0,.5,1,1.5,2}, declared before any new fitting. The sole pilot labels are the
initial uniform ones; adaptive later anchor labels remain in the original G.
Local prediction masses still sum to the original p_i. Each fixed operator has
nonnegative prediction weights and an affine label term. The sampled-Gram
bound supplies the same safe step rule for every fixed operator, with the
numerical step computed from its own Gram matrix; it is not a test-risk guarantee.

## Scope fixed before launch

Only already exposed development worlds 7101–7108, feature SDs .30/.50, coarse
and fine ontologies and reference acquisition caps .05/.10 are used. In each
of these eight cells, the previously selected calibrated-adaptive and
calibrated-fixed historical policies are acquired freshly at .049/.099.
The calibration pilots, dictionaries, risk levels and auxiliary-head settings
are unchanged. There are 128 candidate acquisition banks and 640 candidate
trajectories, with no fresh acquisition for different gamma values on one bank.

The strongest gold and PP-SSL setting in the completed comprehensive replay is
also acquired afresh at .05/.10: 128 reference banks. That completed PP-SSL
search includes all four sources, pilots 8/16 and ratios 1/4, plus the original
pilot4/ratio2 endpoints. Every new trajectory receives the same eleven stopping
checkpoints: 1,2,5,10,20,40,75,150,300,600,1200. Baseline recipes were previously
selected from their broader development families; their stopping point is
selected anew on the same grid. Candidate policy/power/checkpoint selection is
performed only after all 1,024 trajectories finish. The selection criterion is
mean clean cross-entropy, then complete computation, rounds and identifier.
This is development selection, not a confirmation result.

The new method uses the common efficient residual operator, as does gold.
PP-SSL receives the identical five public pilot-mixture multipliers using its
actual initial paid pilot size. It retains its numerically stable original
local blocks and computes both safe endpoint Grams for the mixed gradient.
The online power derivative includes the factor (1-gamma) multiplying its
proxy-gradient difference. Gamma zero reproduces the original PP-SSL rule.
There are 320 PP-SSL and 64 gold trajectories, alongside the 640 candidates;
11,264 checkpoints are saved. The comparator is explicitly named matched
pilot-recycling PP-SSL. No new stabilization is withheld from the controls.
A calibrated-fixed endpoint remains an explicit committed
variant, without attributing its success to adaptivity or transfer.

## Complete resource records and interruption handling

Acquisition, pilot fitting, calibration, planning, packet serialization,
curvature, pilot reconstruction, final training and predictor delivery are
charged. Each gamma alternative inherits its entire fresh acquisition prefix
and adds only its own measured setup/training. Acquisition is physically run
once per bank but fully assigned to every hypothetical deployed alternative.
The original target and all purchased-label ledgers are retained. Logical
payload accounting is simulated communication, not physical network traffic.
Hidden-truth evaluation and artifact export have separate clocks.

The primary disclosed resource scenario remains tariff+10*process_seconds+
1e-6*logical_bytes; the original 15 price pairs are all reported. There is no
arbitrary minimum improvement. Source/configuration hashes and atomic result
pairs support authenticated resume. Results and initial failures remain
immutable. Completed confirmation worlds 7601–7640 and original reserved
worlds 7201–7220 are not accessed. A new independent evaluation requires its
own locked recipes, seeds, reference set and analysis before any outcomes.

Unsuccessful development remains in separate research records and is excluded
from the manuscript and appendix. The report records all cells and determines
whether an independently frozen confirmation is justified.
