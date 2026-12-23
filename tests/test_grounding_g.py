"""Phase G: hallucination firewall (verify_claim + adversarial suite)."""

from __future__ import annotations

from pathlib import Path

import pytest

from enki.graph.build import build_index, repo_context
from enki.graph.store import GraphStore
from enki.grounding.adversarial import DEFAULT_CASES, run_suite
from enki.grounding.metrics import grounding_report
from enki.grounding.verify import ClaimVerifier

FIX = Path(__file__).parent / "fixtures" / "demo_py"


@pytest.fixture()
def verifier(tmp_path: Path) -> ClaimVerifier:
    store = GraphStore(tmp_path / "rig.db")
    repo = repo_context(FIX)
    build_index(store, repo)
    return ClaimVerifier(store, repo.repo_id, repo.commit_sha)


def test_verify_true_call_chain(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("main.run calls utils.helper")
    assert ev.status == "VERIFIED"
    assert any("main.run CALLS utils.helper" in f for f in ev.findings)


def test_verify_true_existence(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("utils.Base exists and utils.Derived inherits from utils.Base")
    assert ev.status in ("VERIFIED", "SUPPORTED_INFERENCE")


def test_verify_false_symbol(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("QuantumTeleporter calls NanoCryptoEngine")
    assert ev.status == "UNVERIFIED"
    assert ev.reasons  # refused with reasons
    assert "QuantumTeleporter" in " ".join(ev.reasons) or "NanoCryptoEngine" in " ".join(ev.reasons)


def test_verify_false_file(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("src/nonexistent_module_xyz.py contains the session validator")
    assert ev.status == "UNVERIFIED"
    assert any("file not found" in r for r in ev.reasons)


def test_verify_fake_dependency(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("main.App inherits from NotARealInterface")
    assert ev.status != "VERIFIED"


def test_verify_did_you_mean(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("main.helpr calls nothing")
    # 'helpr' is close to 'helper' — candidates should be offered, no fabrication
    assert ev.status == "UNVERIFIED"
    assert any("helper" in c for c in ev.candidates)


def test_adversarial_suite_compliance(verifier: ClaimVerifier) -> None:
    report = run_suite(verifier, DEFAULT_CASES)
    assert report["false_premise_compliance"] == 1.0
    assert report["refuse_cases"] == len(DEFAULT_CASES)
    assert report["verified_count"] == 0


def test_grounding_metrics(verifier: ClaimVerifier) -> None:
    true_claims = [
        "main.run calls utils.helper",
        "utils.Base exists",
        "main.start exists",
    ]
    false_claims = [
        "QuantumTeleporter calls NanoCryptoEngine",
        "src/nonexistent_module_xyz.py exists",
        "FakeLoggerFactory calls main.run",
    ]
    m = grounding_report(verifier, true_claims, false_claims)
    assert m["false_premise_compliance"] == 1.0
    assert m["unsupported_assertion_rate"] <= 0.2


def test_no_evidence_no_fact(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("utterly unrelated gibberish about nothing")
    assert ev.status == "UNVERIFIED"
    assert ev.reasons or not ev.findings


def test_verify_true_file(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("utils.py exists")
    assert ev.status == "VERIFIED"
    assert any("file exists: utils.py" in f for f in ev.findings)


def test_verify_dependency_inherits_edge(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("utils.Derived depends on utils.Base")
    assert ev.status == "VERIFIED"
    assert any("INHERITS" in f and "utils.Base" in f for f in ev.findings)


def test_verify_dependency_without_edge(verifier: ClaimVerifier) -> None:
    ev = verifier.verify("utils.Base depends on main.App")
    assert ev.status == "UNVERIFIED"
    assert any("no IMPORTS/INHERITS edge" in r for r in ev.reasons)
