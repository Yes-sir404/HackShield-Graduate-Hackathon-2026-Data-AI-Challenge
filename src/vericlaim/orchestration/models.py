"""Composed validated analysis and decision output."""

from pydantic import BaseModel, ConfigDict

from vericlaim.decision.models import DecisionResult
from vericlaim.schemas.agent_contracts import FinalAnalysisResult


class OrchestratedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis: FinalAnalysisResult
    decision: DecisionResult

    def evaluator_record(self) -> dict[str, object]:
        """Return the compact result fields requested by the challenge evaluator."""
        decision = self.decision
        citations = list(dict.fromkeys([
            *decision.evidence_citations,
            *decision.clause_citations,
        ]))
        return {
            "claim_id": decision.claim_id,
            "decision": decision.decision,
            "coverage_decision": decision.decision,
            "route": decision.route,
            "fraud_risk": decision.fraud_risk,
            "fraud_score": decision.fraud_score,
            "fraud_signals": decision.fraud_signals,
            "eligible_amount_eur": decision.eligible_amount_eur,
            "citations": citations,
            "evidence_citations": decision.evidence_citations,
            "clause_citations": decision.clause_citations,
            "confidence": decision.confidence,
            "needs_human_review": decision.needs_human_review,
            "explanation": decision.explanation,
        }
