"""Separate feature-overlap extension; the original generator is immutable.

Only the Gaussian feature standard deviation is exposed. Centers, labels,
channel metadata, prices, graphs and RNG draw order match IncidentWorld.
The added provenance hashes are evaluator metadata, never controller inputs.
"""
from __future__ import annotations
import hashlib
import json
import time
import numpy as np
from incident_world import IncidentWorld, PublicPool, BASE_PRICES, LABEL_SWAP, readonly, kernels


def _array_sha(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def _state_sha(rng):
    return hashlib.sha256(json.dumps(rng.bit_generator.state, sort_keys=True).encode()).hexdigest()


class FeatureOverlapWorld(IncidentWorld):
    """Same finite incident populations, with one declared feature-noise change."""
    def __init__(self, seed, *, feature_sigma=.12, n_clients=8, n_train=1024,
                 n_test=512, dimension=32, paired_swap=False):
        if (n_clients, n_train, n_test, dimension) != (8, 1024, 512, 32):
            raise ValueError("Keep the original manuscript dimensions")
        if not np.isfinite(feature_sigma) or float(feature_sigma) <= 0:
            raise ValueError("A positive finite declared feature SD is required")
        setup_cpu, setup_wall = time.process_time(), time.perf_counter()
        self.seed, self.paired_swap = int(seed), bool(paired_swap)
        self.feature_sigma = float(feature_sigma)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 401]))
        centers = rng.normal(size=(12, dimension - 1))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        provenance = {
            "seed_key": [int(seed), 401], "feature_sigma": self.feature_sigma,
            "centers_sha256": _array_sha(centers),
            "rng_state_after_centers_sha256": _state_sha(rng),
            "clients": [], "scope": "Evaluator provenance only; unavailable to policies"}
        self._train_labels, self._test_labels = [], []
        self.public_train, self.public_test, self.ledger = [], [], []
        for client in range(n_clients):
            prevalence = rng.dirichlet(np.full(12, .3))
            counts = np.full(12, 4) + rng.multinomial(n_train - 48, prevalence)
            train_y = np.repeat(np.arange(12), counts)
            rng.shuffle(train_y)
            test_y = rng.choice(12, n_test, p=prevalence)
            noise = float(rng.uniform(.02, .15))
            abstain = float(rng.uniform(.01, .08))
            q = kernels(noise, abstain)
            multiplier = float(rng.uniform(.5, 2.))
            edges = np.array([(j, j + 1) for j in range(19)] + [
                (j, k) for j in range(20) for k in range(j + 2, 20) if rng.random() < .08], int)
            names = tuple("svc_" + hashlib.sha256(
                f"{seed}/{client}/{j}".encode()).hexdigest()[:10] for j in range(20))
            missing, age = float(rng.uniform(0, .4)), float(rng.uniform(1, 20))
            local = {
                "client": client, "prevalence_sha256": _array_sha(prevalence),
                "train_labels_sha256": _array_sha(train_y), "test_labels_sha256": _array_sha(test_y),
                "rng_state_before_features_sha256": _state_sha(rng), "feature_draws": []}
            for split, y, destination in (
                    ("train", train_y, self.public_train), ("test", test_y, self.public_test)):
                innovation = rng.normal(size=(len(y), dimension - 1))
                feature = np.column_stack((np.ones(len(y)), centers[y] + self.feature_sigma * innovation))
                feature /= np.maximum(np.linalg.norm(feature, axis=1, keepdims=True), 1.)
                if np.max(np.linalg.norm(feature, axis=1)) > 1 + 1e-12:
                    raise ArithmeticError("Original public feature bound failed")
                destination.append(PublicPool(
                    readonly(feature), readonly(edges), names, missing, age, 1 / n_clients,
                    readonly(BASE_PRICES * multiplier), q))
                local["feature_draws"].append({
                    "split": split, "standard_normal_innovations_sha256": _array_sha(innovation),
                    "rng_state_after_draw_sha256": _state_sha(rng),
                    "feature_sha256": _array_sha(feature)})
            self._train_labels.append(readonly(LABEL_SWAP[train_y] if paired_swap else train_y))
            self._test_labels.append(readonly(LABEL_SWAP[test_y] if paired_swap else test_y))
            provenance["clients"].append(local)
        provenance["rng_state_final_sha256"] = _state_sha(rng)
        self.generation_provenance = provenance
        self.preparation_cpu_seconds = time.process_time() - setup_cpu
        self.preparation_wall_seconds = time.perf_counter() - setup_wall
