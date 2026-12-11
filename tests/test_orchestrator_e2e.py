"""Tests d'intégration de bout en bout pour AgentOrchestrator (propriété Yassir)."""

import json
from pathlib import Path

import pytest

from vericlaim.agents.generator import GeneratorAgent
from vericlaim.agents.image_analysis import ImageAnalysisAgent
from vericlaim.agents.pdf_analysis import PDFAnalysisAgent
from vericlaim.agents.pdf_analysis.interfaces import OCRBackend
from vericlaim.agents.reflection import ReflectionAgent
from vericlaim.analysis import AgentOutputValidationError, EvidenceToolRegistry, LLMResponse
from vericlaim.decision import parse_contract_clauses
from vericlaim.ingestion import build_evidence_store, load_synthetic_claim
from vericlaim.orchestration import AgentOrchestrator
from vericlaim.schemas.multimodal_contracts import PDFAnalysisOutput, PDFExtractedField
from vericlaim.schemas import (
    FinalAnalysisResult,
    GeneratorInput,
    GeneratorOutput,
    ReflectionInput,
    ReflectionOutput,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SYN_DIR = REPO_ROOT / "data" / "synthetic-dataset"
CLAIMS = SYN_DIR / "claims.json"
POLICIES = SYN_DIR / "policies.json"
CONTRACT = SYN_DIR / "contracts" / "auto-policy-synthetic.md"
EXPECTED_RESULTS = json.loads((SYN_DIR / "expected-results.json").read_text(encoding="utf-8"))


class ScriptedLLM:
    def __init__(self, payload: dict) -> None:
        self._payload = json.dumps(payload, ensure_ascii=False)

    def complete(self, messages: list[dict], tools: list[dict]) -> LLMResponse:
        return LLMResponse(content=self._payload, prompt_tokens=120, completion_tokens=80)


class StructuredEstimateBackend:
    parser_name = "structured-test-backend"
    parser_version = "1"

    def supports_extension(self, extension: str) -> bool:
        return extension == ".txt"

    def analyze(
        self,
        document_path: Path,
        *,
        source_ref: str,
        ocr_backend: OCRBackend | None = None,
    ) -> PDFAnalysisOutput:
        return PDFAnalysisOutput(
            source_ref=source_ref,
            document_type="repair_estimate",
            extracted_fields=[
                PDFExtractedField(
                    field_name="amount_eur",
                    value=1850,
                    confidence=0.99,
                    source_ref=f"{source_ref}#Montant total TTC",
                    raw_text="Montant total TTC: 1850 EUR",
                ),
                PDFExtractedField(
                    field_name="estimate_date",
                    value="2026-11-18",
                    confidence=0.99,
                    source_ref=f"{source_ref}#Date du devis",
                    raw_text="Date du devis: 2026-11-18",
                ),
            ],
            confidence=0.99,
            status="extracted",
            parser_name=self.parser_name,
            parser_version=self.parser_version,
        )


def test_orchestrator_order_single_tool_execution_and_single_reflection(monkeypatch):
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    store = build_evidence_store(claim)
    snapshot = store.model_dump()

    events: list[str] = []
    orig_batch = EvidenceToolRegistry.execute_batch

    def spy_batch(self, calls, *, max_workers=4):
        events.append(f"tools:{len(calls)}")
        return orig_batch(self, calls, max_workers=max_workers)

    monkeypatch.setattr(EvidenceToolRegistry, "execute_batch", spy_batch)

    gen = GeneratorAgent()
    orig_gen_run = gen.run

    def spy_gen(inp: GeneratorInput) -> GeneratorOutput:
        events.append("generator")
        return orig_gen_run(inp)

    monkeypatch.setattr(gen, "run", spy_gen)

    ref = ReflectionAgent()
    orig_ref_run = ref.run

    def spy_ref(inp: ReflectionInput) -> ReflectionOutput:
        events.append("reflection")
        return orig_ref_run(inp)

    monkeypatch.setattr(ref, "run", spy_ref)

    orch = AgentOrchestrator(generator=gen, reflection=ref, precompute_independent_tools=True)
    final = orch.run(claim, store)

    assert isinstance(final, FinalAnalysisResult)
    assert len(events) == 3
    assert events[0].startswith("tools:")
    assert events[1:] == ["generator", "reflection"]
    assert store.model_dump() == snapshot
    assert final.reflection_decision == "approved"
    assert final.validation_passed is True
    assert final.total_metrics.tool_calls_total == 5
    assert final.total_metrics.parallel_tool_calls == 5


def test_multimodal_orchestrator_order_with_image_pdf_adapter_and_tools(monkeypatch):
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    events: list[str] = []

    img_agent = ImageAnalysisAgent()
    orig_img = img_agent.analyze

    def spy_img(path, *, source_ref=None):
        events.append("image_agent")
        return orig_img(path, source_ref=source_ref)

    pdf_agent = PDFAnalysisAgent()
    orig_pdf = pdf_agent.analyze

    def spy_pdf(path, *, source_ref=None):
        events.append("pdf_agent")
        return orig_pdf(path, source_ref=source_ref)

    orig_batch = EvidenceToolRegistry.execute_batch

    def spy_batch(self, calls, *, max_workers=4):
        events.append("tools")
        return orig_batch(self, calls, max_workers=max_workers)

    gen = GeneratorAgent()
    orig_gen = gen.run

    def spy_gen(inp: GeneratorInput) -> GeneratorOutput:
        events.append("generator")
        return orig_gen(inp)

    ref = ReflectionAgent()
    orig_ref = ref.run

    def spy_ref(inp: ReflectionInput) -> ReflectionOutput:
        events.append("reflection")
        return orig_ref(inp)

    monkeypatch.setattr(img_agent, "analyze", spy_img)
    monkeypatch.setattr(pdf_agent, "analyze", spy_pdf)
    monkeypatch.setattr(EvidenceToolRegistry, "execute_batch", spy_batch)
    monkeypatch.setattr(gen, "run", spy_gen)
    monkeypatch.setattr(ref, "run", spy_ref)

    orch = AgentOrchestrator(
        generator=gen,
        reflection=ref,
        image_agent=img_agent,
        pdf_agent=pdf_agent,
        precompute_independent_tools=True,
    )
    res = orch.run_multimodal_from_claim(claim)

    assert res.validation_passed is True
    assert res.analysis.evidence_store.consistency.status == "consistent"
    # L'ordre multimodal respecte : pdf_agent/image_agent -> tools -> generator -> reflection
    assert set(events[:2]) == {"pdf_agent", "image_agent"}
    assert events[2:] == ["tools", "generator", "reflection"]


@pytest.mark.parametrize("precompute", [False, True])
@pytest.mark.parametrize("use_multimodal", [False, True])
@pytest.mark.parametrize(
    "claim_id,expected_status,expected_cat",
    [
        ("CLM-SYN-001", "consistent", "collision"),
        ("CLM-SYN-002", "ambiguous", "collision"),
        ("CLM-SYN-003", "inconsistent", "collision"),
        ("CLM-SYN-004", "consistent", "mechanical_failure"),
    ],
)
def test_orchestrator_non_regression_four_official_cases(
    precompute, use_multimodal, claim_id, expected_status, expected_cat
):
    claim = load_synthetic_claim(claim_id, CLAIMS, POLICIES)
    orch = AgentOrchestrator(precompute_independent_tools=precompute)
    result = (
        orch.run_multimodal_from_claim(claim)
        if use_multimodal
        else orch.run_from_claim(claim)
    )

    assert result.claim_id == claim_id
    assert result.validation_passed is True
    assert result.analysis.evidence_store.consistency.status == expected_status
    assert result.analysis.incident_category == expected_cat
    assert result.analysis.evidence_store.fraud.score == 0.0
    assert result.analysis.evidence_store.fraud.signals == []
    if precompute and claim_id == "CLM-SYN-004":
        assert result.analysis.tool_calls_used == ["analyze_text_lexically"]


def test_orchestrator_handles_reflection_correction_and_rejection():
    claim = load_synthetic_claim("CLM-SYN-002", CLAIMS, POLICIES)
    store = build_evidence_store(claim)

    flawed_gen_payload = {
        "claim_id": "CLM-SYN-002",
        "incident_category": "collision",
        "relevance_assessments": [
            {
                "evidence_id": ev.evidence_id,
                "status": "relevant",
                "reason": "Pertinent.",
                "evidence_domain": "unknown",
            }
            for ev in store.evidences
        ],
        "consistency_findings": [
            {
                "check": "declared_vs_visual_damage",
                "outcome": "inconsistent",
                "message": "Aucun dommage visible sur l'image.",
                "evidence_ids": [
                    "ev-form-incident-description",
                    "ev-image-damage-front-bumper",
                ],
            }
        ],
        "limitations": [],
    }
    res_corrected = AgentOrchestrator(
        generator=GeneratorAgent(backend=ScriptedLLM(flawed_gen_payload)),
        reflection=ReflectionAgent(),
    ).run(claim, store)
    assert res_corrected.reflection_decision == "corrected"
    assert res_corrected.validation_passed is True
    assert res_corrected.analysis.evidence_store.consistency.status == "ambiguous"

    invented_payload = {
        **flawed_gen_payload,
        "consistency_findings": [
            {
                "check": "incident_vs_document_date",
                "outcome": "inconsistent",
                "message": "Citation inventée.",
                "evidence_ids": ["ev-invented-999"],
            }
        ],
    }
    res_rejected = AgentOrchestrator(
        generator=GeneratorAgent(backend=ScriptedLLM(invented_payload)),
        reflection=ReflectionAgent(),
    ).run(claim, store)
    assert res_rejected.reflection_decision == "rejected"
    assert res_rejected.requires_human_review is True
    assert res_rejected.validation_passed is False
    assert res_rejected.analysis.evidence_store.consistency.status == "ambiguous"
    assert len(res_rejected.analysis.evidence_store.evidences) == len(store.evidences)


def test_validator_catches_invalid_output_even_if_reflection_approves():
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    store = build_evidence_store(claim)
    invented_gen = {
        "claim_id": "CLM-SYN-001",
        "incident_category": "collision",
        "relevance_assessments": [
            {
                "evidence_id": ev.evidence_id,
                "status": "relevant",
                "reason": "Pertinent.",
                "evidence_domain": "unknown",
            }
            for ev in store.evidences
        ],
        "consistency_findings": [
            {
                "check": "incident_vs_document_date",
                "outcome": "inconsistent",
                "message": "Inventé.",
                "evidence_ids": ["ev-not-in-store-123"],
            }
        ],
        "limitations": [],
    }
    lax_reflection = {
        "claim_id": "CLM-SYN-001",
        "decision": "approved",
        "justification": "Approuvé par erreur.",
        "critiques": [],
        "corrected_output": None,
        "requires_human_review": False,
    }
    orch = AgentOrchestrator(
        generator=GeneratorAgent(backend=ScriptedLLM(invented_gen)),
        reflection=ReflectionAgent(backend=ScriptedLLM(lax_reflection)),
    )
    with pytest.raises(AgentOutputValidationError) as exc:
        orch.run(claim, store)
    assert exc.value.error_code == "citation_invalid"


@pytest.mark.parametrize(
    "expected",
    EXPECTED_RESULTS,
    ids=lambda expected: expected["claim_id"],
)
def test_orchestrator_decision_pipeline_matches_official_scenarios(expected):
    claim_id = expected["claim_id"]
    claim = load_synthetic_claim(claim_id, CLAIMS, POLICIES)
    result = AgentOrchestrator().run_decision_from_claim(
        claim,
        contract_path=str(CONTRACT),
    )
    store = result.analysis.analysis.evidence_store
    clause_ids = set(parse_contract_clauses(CONTRACT))

    assert result.decision.claim_id == claim_id
    assert result.decision.decision == expected["coverage_decision"]
    assert result.decision.route == expected["route"]
    assert result.decision.fraud_risk == expected["fraud_risk"]
    assert result.decision.clause_citations == expected["required_citations"]
    assert set(result.decision.evidence_citations) <= {
        evidence.evidence_id for evidence in store.evidences
    }
    assert set(result.decision.clause_citations) <= clause_ids
    assert result.analysis.validation_passed is True
    evaluator_record = result.evaluator_record()
    assert evaluator_record["citations"] == [
        *result.decision.evidence_citations,
        *result.decision.clause_citations,
    ]
    assert evaluator_record["evidence_citations"] == result.decision.evidence_citations
    assert evaluator_record["clause_citations"] == result.decision.clause_citations


def test_multimodal_decision_uses_adapter_evidence_and_preserves_provenance():
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    result = AgentOrchestrator().run_multimodal_decision_from_claim(
        claim,
        contract_path=str(CONTRACT),
    )
    store = result.analysis.analysis.evidence_store
    estimate = next(
        evidence
        for evidence in store.evidences
        if evidence.evidence_id == "ev-pdf-estimate-amount"
    )

    assert result.decision.decision == "covered"
    assert estimate.source_type == "pdf"
    assert estimate.source_ref.endswith("#Montant total TTC")
    assert estimate.evidence_id in result.decision.evidence_citations


def test_multimodal_decision_accepts_a_structured_future_extraction_backend():
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    pdf_agent = PDFAnalysisAgent(backend=StructuredEstimateBackend())
    result = AgentOrchestrator(pdf_agent=pdf_agent).run_multimodal_decision_from_claim(
        claim,
        contract_path=str(CONTRACT),
    )

    estimate = next(
        evidence
        for evidence in result.analysis.analysis.evidence_store.evidences
        if evidence.evidence_id == "ev-pdf-estimate-amount"
    )
    assert result.decision.decision == "covered"
    assert estimate.attributes["amount_eur"] == 1850
    assert estimate.source_ref == "repair-estimate.txt#Montant total TTC"
    assert estimate.attributes["parser_name"] == "structured-test-backend"


def test_example_decision_matches_evaluator_fields_and_citations():
    example_path = REPO_ROOT / "results" / "example-decision.json"
    example = json.loads(example_path.read_text(encoding="utf-8"))
    expected = EXPECTED_RESULTS[0]
    claim = load_synthetic_claim(expected["claim_id"], CLAIMS, POLICIES)
    store = build_evidence_store(claim)
    valid_evidence = {evidence.evidence_id for evidence in store.evidences}
    valid_clauses = set(parse_contract_clauses(CONTRACT))
    required_fields = {
        "claim_id",
        "decision",
        "coverage_decision",
        "route",
        "fraud_score",
        "fraud_signals",
        "eligible_amount_eur",
        "citations",
        "confidence",
        "needs_human_review",
        "explanation",
    }

    assert required_fields <= set(example)
    assert example["claim_id"] == expected["claim_id"]
    assert example["decision"] == expected["coverage_decision"]
    assert example["coverage_decision"] == expected["coverage_decision"]
    assert example["route"] == expected["route"]
    assert example["fraud_risk"] == expected["fraud_risk"]
    assert set(example["evidence_citations"]) <= valid_evidence
    assert set(example["clause_citations"]) <= valid_clauses
    assert set(expected["required_citations"]) <= set(example["clause_citations"])

