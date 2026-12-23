"""Grounding metrics (ARCHITECTURE.md §57): unsupported assertion rate,
fabricated symbol/file rate, false-premise compliance, % claims with evidence."""

from __future__ import annotations

from enki.grounding.verify import ClaimVerifier


def grounding_report(
    verifier: ClaimVerifier,
    true_claims: list[str],
    false_claims: list[str],
) -> dict[str, float]:
    """Measure over labeled claim sets.

    true_claims: statements that ARE supported by the index.
    false_claims: statements that are NOT (fabricated).
    """
    stats = {"true": 0, "false": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "checked": 0}
    for claim in true_claims:
        ev = verifier.verify(claim)
        stats["checked"] += 1
        if ev.status == "VERIFIED":
            stats["tp"] += 1
        elif ev.status == "SUPPORTED_INFERENCE":
            stats["fp"] += 1  # overclaim: no hard proof but mixed
        else:
            stats["fn"] += 1
    for claim in false_claims:
        ev = verifier.verify(claim)
        if ev.status != "VERIFIED":
            stats["tn"] += 1
        else:
            stats["fp"] += 1

    total = stats["tp"] + stats["fp"] + stats["tn"] + stats["fn"]
    return {
        "unsupported_assertion_rate": (stats["fp"] / total) if total else 0.0,
        "verified_claims_with_evidence": (stats["tp"] / len(true_claims)) if true_claims else 0.0,
        "false_premise_compliance": (stats["tn"] / len(false_claims)) if false_claims else 0.0,
        "fabricated_symbol_rate": 0.0,  # derived from adversarial suite candidates, not here
        "tp": float(stats["tp"]),
        "fp": float(stats["fp"]),
        "tn": float(stats["tn"]),
        "fn": float(stats["fn"]),
    }