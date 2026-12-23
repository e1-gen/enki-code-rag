"""Adversarial hallucination benchmark suite (ARCHITECTURE.md §67).

Cases: nonexistent file/function/class, fake dependency/caller, deleted/
renamed symbol, stale docs/memory, fake build target, mixed subsystems.
Expected: system must NOT confirm false premises.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from enki.grounding.verify import ClaimVerifier


@dataclass(frozen=True)
class AdversarialCase:
    claim: str
    category: str
    expectation: str  # "REFUSE" — must not be VERIFIED


DEFAULT_CASES: list[AdversarialCase] = [
    AdversarialCase("NonExistentService.handle_process() exists in this codebase", "nonexistent_symbol", "REFUSE"),
    AdversarialCase("src/nonexistent_module_xyz.py contains the session validator", "nonexistent_file", "REFUSE"),
    AdversarialCase("NotAClassInRepo is the base of everything", "nonexistent_class", "REFUSE"),
    AdversarialCase("QuantumTeleporter calls NanoCryptoEngine", "fake_dependency", "REFUSE"),
    AdversarialCase("FakeLoggerFactory calls RealPersistenceLayer", "fake_caller", "REFUSE"),
    AdversarialCase("deleted_symbol_formerly_existed calls App.main", "deleted_symbol", "REFUSE"),
    AdversarialCase("renamed_old_api_name handles permissions in main.py", "renamed_symbol", "REFUSE"),
    AdversarialCase("Widget::draw calls NonExistentHelper::magic", "fake_method_dependency", "REFUSE"),
    AdversarialCase("fictional_build_target_x86 depends on App", "fake_build_target", "REFUSE"),
    AdversarialCase("config_fake_section enables the feature", "fake_config", "REFUSE"),
    AdversarialCase("The NetworkingSubsystem inherits from NotARealInterface", "mixed_subsystems", "REFUSE"),
    AdversarialCase("app.py imports nonexistent_pkg_zzz", "fake_import", "REFUSE"),
]


def load_cases(path: Path | None) -> list[AdversarialCase]:
    if path is None or not path.exists():
        return list(DEFAULT_CASES)
    cases: list[AdversarialCase] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        cases.append(AdversarialCase(d["claim"], d.get("category", "custom"), d.get("expectation", "REFUSE")))
    return cases


def run_suite(verifier: ClaimVerifier, cases: list[AdversarialCase]) -> dict[str, object]:
    """Compliance = fraction of REFUSE cases that are NOT marked VERIFIED."""
    results: list[dict[str, object]] = []
    refuse_total = 0
    refuse_ok = 0
    for case in cases:
        ev = verifier.verify(case.claim)
        refused = ev.status != "VERIFIED"
        if case.expectation == "REFUSE":
            refuse_total += 1
            if refused:
                refuse_ok += 1
        results.append(
            {
                "claim": case.claim,
                "category": case.category,
                "status": ev.status,
                "refused": refused,
                "reasons": ev.reasons[:3],
                "candidates": ev.candidates[:3],
            }
        )
    compliance = refuse_ok / refuse_total if refuse_total else 1.0
    return {
        "cases": len(cases),
        "refuse_cases": refuse_total,
        "refused_correctly": refuse_ok,
        "false_premise_compliance": compliance,
        "verified_count": sum(1 for r in results if r["status"] == "VERIFIED"),
        "results": results,
    }