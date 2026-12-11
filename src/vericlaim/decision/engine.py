"""Deterministic coverage, fraud-risk, and final-decision engine."""

from datetime import date
from typing import Iterable

from vericlaim.decision.models import ContractClause, DecisionResult
from vericlaim.schemas.evidence import Evidence, EvidenceStore


def _find(store: EvidenceStore, evidence_id: str) -> Evidence | None:
    return next((ev for ev in store.evidences if ev.evidence_id == evidence_id), None)


def _valid_citations(store: EvidenceStore, evidence_ids: Iterable[str]) -> list[str]:
    valid = {ev.evidence_id for ev in store.evidences}
    return [evidence_id for evidence_id in evidence_ids if evidence_id in valid]


def evaluate_decision(
    store: EvidenceStore,
    clauses: dict[str, ContractClause],
) -> DecisionResult:
    """Blindly evaluate a validated EvidenceStore against existing contract clauses."""
    if not isinstance(store, EvidenceStore):
        raise TypeError("store must be an EvidenceStore.")

    clause_ids = set(clauses)
    valid_clause_ids = {"C-01", "C-02", "C-03", "C-04", "C-05"}
    unknown = valid_clause_ids - clause_ids
    if unknown:
        raise ValueError(f"Missing required contract clauses: {sorted(unknown)}")

    description = _find(store, "ev-form-incident-description")
    policy = _find(store, "ev-policy-coverage")
    incident_date_ev = _find(store, "ev-form-incident-date")
    estimate_amount = _find(store, "ev-pdf-estimate-amount")
    estimate_date = _find(store, "ev-pdf-estimate-date")

    incident_type = (
        str(description.attributes.get("incident_type", "")).lower()
        if description is not None
        else ""
    )
    coverages = (
        [str(item) for item in policy.attributes.get("coverages", [])]
        if policy is not None
        else []
    )
    deductible = (
        float(policy.attributes["deductible_eur"])
        if policy is not None
        else 0.0
    )

    evidence_citations = [
        "ev-form-incident-description",
        "ev-form-incident-date",
        "ev-policy-coverage",
    ]
    if estimate_amount is not None:
        evidence_citations.append("ev-pdf-estimate-amount")
    evidence_citations = _valid_citations(store, evidence_citations)

    contradictions: list[str] = []
    if incident_date_ev is not None and estimate_date is not None:
        try:
            incident_date = date.fromisoformat(str(incident_date_ev.attributes["incident_date"]))
            estimate_date_value = date.fromisoformat(str(estimate_date.attributes["estimate_date"]))
            if estimate_date_value < incident_date or (estimate_date_value - incident_date).days > 7:
                contradictions.append(
                    "The repair estimate date conflicts with the reported incident date."
                )
        except (KeyError, ValueError, TypeError):
            contradictions.append("The incident and estimate dates could not be compared reliably.")

    declared_amount = _find(store, "ev-form-declared-amount")
    if declared_amount is not None and estimate_amount is not None:
        try:
            declared = float(declared_amount.attributes["declared_amount_eur"])
            estimated = float(estimate_amount.attributes["amount_eur"])
            if abs(declared - estimated) > max(1.0, declared * 0.10):
                contradictions.append("The declared amount materially differs from the repair estimate.")
        except (KeyError, ValueError, TypeError):
            contradictions.append("The declared and estimate amounts could not be compared reliably.")

    if incident_type == "mechanical_failure" or "collision_damage" not in coverages:
        return DecisionResult(
            claim_id=store.claim_id,
            decision="not_covered",
            route="automatic",
            fraud_risk="low",
            fraud_score=0.05,
            fraud_signals=[],
            evidence_citations=evidence_citations,
            clause_citations=["C-02"],
            confidence=0.95,
            needs_human_review=False,
            explanation="The incident is excluded from collision damage coverage under clause C-02.",
        )

    if contradictions:
        return DecisionResult(
            claim_id=store.claim_id,
            decision="undetermined",
            route="fraud_review",
            fraud_risk="high",
            fraud_score=0.85,
            fraud_signals=contradictions,
            evidence_citations=evidence_citations,
            clause_citations=["C-01", "C-04"],
            confidence=0.90,
            needs_human_review=True,
            explanation=(
                "Material contradictions require fraud review; a fraud signal is not proof of fraud."
            ),
        )

    if estimate_amount is None or store.consistency.status == "ambiguous":
        return DecisionResult(
            claim_id=store.claim_id,
            decision="undetermined",
            route="human_review",
            fraud_risk="unknown",
            fraud_score=0.20,
            fraud_signals=[],
            evidence_citations=evidence_citations,
            clause_citations=["C-03"],
            confidence=0.85,
            needs_human_review=True,
            explanation="Required repair evidence is missing, so the claim requires human review.",
        )

    estimated_amount = float(estimate_amount.attributes["amount_eur"])
    eligible_amount = max(0.0, estimated_amount - deductible)
    return DecisionResult(
        claim_id=store.claim_id,
        decision="covered",
        route="automatic",
        fraud_risk="low",
        fraud_score=0.10,
        fraud_signals=[],
        eligible_amount_eur=eligible_amount,
        evidence_citations=evidence_citations,
        clause_citations=["C-01", "C-05"],
        confidence=0.91,
        needs_human_review=False,
        explanation=(
            f"Collision coverage applies; the deductible of {deductible:g} EUR is subtracted "
            f"from the {estimated_amount:g} EUR repair estimate."
        ),
    )
