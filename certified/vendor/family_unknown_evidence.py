"""Second-stage development menu: the family noise profile is also unknown.

The original known-family menu remains unchanged. A complete local hypothesis
still specifies every channel jointly. This separate benchmark changes only
the two profile-dependent family replacement probabilities and its manifest.
"""
from __future__ import annotations
import hashlib
import json
import numpy as np
from stochastic_evidence import (
    StochasticMenu, build_shared_permutation_menu, readonly,
)


def build_unknown_family_menu(n_clients=8, K=12, groups=4,
        price_multipliers=None, family_rates=(.10, .55),
        fine_profiles=((.10, .08, .03), (.55, .20, .08))):
    rates = np.asarray(family_rates, float)
    profiles = np.asarray(fine_profiles, float)
    if (profiles.ndim != 2 or profiles.shape[1] != 3
            or rates.shape != (len(profiles),) or not np.isfinite(rates).all()
            or np.any(rates <= 0) or np.any(rates >= 1)):
        raise ValueError("One strictly interior family rate per fine-noise profile required")
    base = build_shared_permutation_menu(
        n_clients=n_clients, K=K, groups=groups,
        price_multipliers=price_multipliers, noise_profiles=profiles)
    permutations = len(base.manifest["permutations"])
    tuples = []
    for h, old in enumerate(base.kernels[0]):
        profile = h // permutations
        family = (1 - rates[profile]) * base.coarse + rates[profile] / groups
        tuples.append((readonly(family),) + tuple(old[1:]))
    manifest = dict(base.manifest)
    manifest.update({
        "protocol_revision": "second_stage_unknown_family_shared_profile",
        "parent_known_family_menu_sha256": base.sha256,
        "family_uniform_replacement_probabilities": rates.tolist(),
        "noise_profiles": np.column_stack((rates, profiles)).tolist(),
        "family_channel_known": False,
        "unknown_shared_noise_profile": len(profiles) > 1,
        "known_noise_rates_unknown_shared_permutation": False,
        "development_revision": (
            "Family reliability is now uncertain and shared with the complete "
            "profile. The original known-family experiment is retained as a boundary."),
    })
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return StochasticMenu(
        tuple(tuple(tuples) for _ in range(n_clients)),
        base.prices, base.gold_prices, base.coarse, base.source_names,
        manifest, digest)
