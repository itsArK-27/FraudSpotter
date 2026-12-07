"""
FraudSpotter 2.0 — Bridging Consensus Validation Benchmark
==========================================================
Demonstrates why X-Style Biased Matrix Factorization (BMF) with lambda_i = 5 * lambda_f
defeats coordinated same-faction bot brigades while elevating genuine cross-partisan
consensus. Prints exact Majority Vote vs. BMF Bridging Score (i_n) outputs.

Usage:
    python scripts/validate_bridging.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bridging_service import BiasedMatrixFactorization, _load_bridging_config


def _build_baseline_history() -> List[Tuple[str, str, float]]:
    """Create a balanced 2-faction historical rating matrix (10 Faction A, 10 Faction B)."""
    records: List[Tuple[str, str, float]] = []
    for k in range(1, 7):
        sign = 1.0 if k % 2 == 1 else -1.0
        for u in range(1, 11):
            records.append((f"faction_a_{u}", f"hist_pol_{k}", sign))
            records.append((f"faction_b_{u}", f"hist_pol_{k}", -sign))
    return records


def _run_scenario(
    name: str,
    target_ratings: List[Tuple[str, str, float]],
    extra_history: List[Tuple[str, str, float]],
    cfg: Dict[str, object],
) -> Dict[str, object]:
    """Fit BMF on baseline + scenario ratings and compute summary metrics."""
    baseline = _build_baseline_history()
    all_records = baseline + extra_history + target_ratings

    solver = BiasedMatrixFactorization(
        latent_dim=int(cfg.get("latent_dim", 1)),
        lambda_intercept=float(cfg.get("lambda_intercept", 0.15)),
        lambda_factor=float(cfg.get("lambda_factor", 0.03)),
        epochs=int(cfg.get("epochs", 300)),
        lr=float(cfg.get("lr", 0.05)),
        seed=42,
    )
    fitted = solver.fit(all_records)

    target_claim = target_ratings[0][1]
    i_n = float(fitted["claim_intercepts"].get(target_claim, 0.0))
    f_n_raw = fitted["claim_factors"].get(target_claim, 0.0)
    f_n = float(f_n_raw[0] if isinstance(f_n_raw, list) else f_n_raw)

    pos_votes = sum(1 for _, _, r in target_ratings if r > 0)
    neg_votes = sum(1 for _, _, r in target_ratings if r < 0)
    maj_score = (pos_votes - neg_votes) / len(target_ratings)
    maj_label = f"+{maj_score:.2f} ({pos_votes}+/{neg_votes}-)" if maj_score >= 0 else f"{maj_score:.2f} ({pos_votes}+/{neg_votes}-)"

    user_factors = fitted["user_factors"]
    rater_factors = [
        float(user_factors[u][0] if isinstance(user_factors[u], list) else user_factors[u])
        for u, _, _ in target_ratings
        if u in user_factors
    ]
    helpful_thresh = float(cfg.get("helpful_threshold", 0.40))
    cross_partisan = (
        abs(i_n) >= helpful_thresh
        and any(v < -0.05 for v in rater_factors)
        and any(v > 0.05 for v in rater_factors)
    )

    if cross_partisan and i_n >= helpful_thresh:
        status = "BRIDGING_CONSENSUS_REAL"
    elif cross_partisan and i_n <= -helpful_thresh:
        status = "BRIDGING_CONSENSUS_FAKE"
    else:
        status = "POLARIZED_NO_CONSENSUS"

    return {
        "scenario": name,
        "majority_vote": maj_label,
        "i_n": i_n,
        "f_n": f_n,
        "cross_partisan": cross_partisan,
        "status": status,
    }


def main() -> None:
    cfg = _load_bridging_config()

    # Scenario 1: 100 coordinated same-faction bots upvoting (+1)
    bot_hist: List[Tuple[str, str, float]] = []
    for k in range(1, 7):
        sign = 1.0 if k % 2 == 1 else -1.0
        for b in range(100):
            bot_hist.append((f"bot_{b}", f"hist_pol_{k}", sign))
    s1_target = [(f"bot_{b}", "claim_bot_brigade", 1.0) for b in range(100)]

    # Scenario 2: 20 cross-partisan users (10 Faction A + 10 Faction B) agreeing (+1)
    s2_target = (
        [(f"faction_a_{u}", "claim_cp_real", 1.0) for u in range(1, 11)]
        + [(f"faction_b_{u}", "claim_cp_real", 1.0) for u in range(1, 11)]
    )

    # Scenario 3: 20 cross-partisan users (10 Faction A + 10 Faction B) refuting (-1)
    s3_target = (
        [(f"faction_a_{u}", "claim_cp_fake", -1.0) for u in range(1, 11)]
        + [(f"faction_b_{u}", "claim_cp_fake", -1.0) for u in range(1, 11)]
    )

    # Scenario 4: Polarized split (10 Faction A upvote +1, 10 Faction B downvote -1)
    s4_target = (
        [(f"faction_a_{u}", "claim_polarized", 1.0) for u in range(1, 11)]
        + [(f"faction_b_{u}", "claim_polarized", -1.0) for u in range(1, 11)]
    )

    rows = [
        _run_scenario("100 Same-Faction Bots (+1)", s1_target, bot_hist, cfg),
        _run_scenario("20 Cross-Partisan Agree (+1)", s2_target, [], cfg),
        _run_scenario("20 Cross-Partisan Refute (-1)", s3_target, [], cfg),
        _run_scenario("20 Polarized Split (10+ / 10-)", s4_target, [], cfg),
    ]

    print("\nFraudSpotter 2.0 — Biased Matrix Factorization (BMF) Benchmark")
    print(
        f"Hyperparams: lambda_i={cfg.get('lambda_intercept', 0.15)}, "
        f"lambda_f={cfg.get('lambda_factor', 0.03)} (ratio 5:1), "
        f"threshold={cfg.get('helpful_threshold', 0.40)}, epochs={cfg.get('epochs', 300)}"
    )
    print("-" * 108)
    print(
        f"{'Scenario':<32} | {'Majority Vote':<19} | {'BMF i_n':>8} | {'Factor f_n':>10} | {'Cross-Partisan':<14} | {'Consensus Status'}"
    )
    print("-" * 108)
    for row in rows:
        print(
            f"{row['scenario']:<32} | {row['majority_vote']:<19} | "
            f"{row['i_n']:>+8.4f} | {row['f_n']:>+10.4f} | "
            f"{str(row['cross_partisan']):<14} | {row['status']}"
        )
    print("-" * 108)


if __name__ == "__main__":
    main()

