"""Validated contract and final-decision models for Milestone 3."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from vericlaim.schemas.evidence import NonEmptyStr, UnitScore

CoverageDecision = Literal["covered", "not_covered", "undetermined"]
DecisionRoute = Literal["automatic", "human_review", "fraud_review"]
FraudRisk = Literal["low", "unknown", "high"]


class ContractClause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clause_id: str = Field(pattern=r"^C-[0-9]+$")
    title: NonEmptyStr
    text: NonEmptyStr


class DecisionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: NonEmptyStr
    decision: CoverageDecision
    route: DecisionRoute
    fraud_risk: FraudRisk
    fraud_score: UnitScore
    fraud_signals: list[str] = Field(default_factory=list)
    eligible_amount_eur: float | None = Field(default=None, ge=0.0)
    evidence_citations: list[str] = Field(default_factory=list)
    clause_citations: list[str] = Field(default_factory=list)
    confidence: UnitScore
    needs_human_review: bool
    explanation: NonEmptyStr
