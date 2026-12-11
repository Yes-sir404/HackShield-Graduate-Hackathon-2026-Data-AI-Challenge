"""Tests for deterministic Milestone 3 coverage and fraud routing."""

from pathlib import Path

import pytest

from vericlaim.decision import evaluate_decision, parse_contract_clauses
from vericlaim.ingestion import build_evidence_store, load_synthetic_claim


REPO_ROOT = Path(__file__).resolve().parents[1]
CLAIMS = REPO_ROOT / "data" / "synthetic-dataset" / "claims.json"
POLICIES = REPO_ROOT / "data" / "synthetic-dataset" / "policies.json"
CONTRACT = REPO_ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"


def _evaluate(claim_id: str):
    claim = load_synthetic_claim(claim_id, CLAIMS, POLICIES)
    store = build_evidence_store(claim)
    clauses = parse_contract_clauses(CONTRACT)
    return evaluate_decision(store, clauses)


def test_official_covered_claim_applies_deductible():
    result = _evaluate("CLM-SYN-001")

    assert result.decision == "covered"
    assert result.route == "automatic"
    assert result.fraud_risk == "low"
    assert result.eligible_amount_eur == 1550.0
    assert result.clause_citations == ["C-01", "C-05"]
    assert set(result.evidence_citations) <= {
        ev.evidence_id
        for ev in build_evidence_store(
            load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
        ).evidences
    }


def test_missing_estimate_routes_to_human_review():
    result = _evaluate("CLM-SYN-002")

    assert result.decision == "undetermined"
    assert result.route == "human_review"
    assert result.fraud_risk == "unknown"
    assert result.fraud_signals == []
    assert result.clause_citations == ["C-03"]


def test_material_contradiction_routes_to_fraud_review_not_accusation():
    result = _evaluate("CLM-SYN-003")

    assert result.decision == "undetermined"
    assert result.route == "fraud_review"
    assert result.fraud_risk == "high"
    assert result.fraud_signals
    assert result.clause_citations == ["C-01", "C-04"]
    assert "proof of fraud" in result.explanation


def test_mechanical_failure_is_not_covered_with_low_fraud_risk():
    result = _evaluate("CLM-SYN-004")

    assert result.decision == "not_covered"
    assert result.route == "automatic"
    assert result.fraud_risk == "low"
    assert result.fraud_signals == []
    assert result.clause_citations == ["C-02"]


def test_missing_contract_clause_is_rejected():
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    store = build_evidence_store(claim)
    clauses = parse_contract_clauses(CONTRACT)
    clauses.pop("C-05")

    with pytest.raises(ValueError, match="C-05"):
        evaluate_decision(store, clauses)
