import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vericlaim.adapters import EvidenceAdapter
from vericlaim.agents.pdf_analysis.gemini_backend import (
    FIELD_NAMES,
    GeminiImageObservation,
    GeminiImageRouter,
    GeminiPDFAnalysisBackend,
    GeminiPDFObservation,
)
from vericlaim.agents.pdf_analysis.agent import PDFAnalysisAgent
from vericlaim.decision import parse_contract_clauses
from vericlaim.ingestion import load_synthetic_claim
from vericlaim.orchestration import AgentOrchestrator
from vericlaim.schemas.claim import AttachmentRef
from vericlaim.schemas.multimodal_contracts import ImageAnalysisOutput, PDFAnalysisOutput

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
MODEL = "gemini-3.5-flash-lite"
CONTRACT = (
    REPO_ROOT
    / "data/synthetic-dataset/contracts/auto-policy-synthetic.md"
)
CLAIMS = REPO_ROOT / "data/synthetic-dataset/claims.json"
POLICIES = REPO_ROOT / "data/synthetic-dataset/policies.json"
GROUND_TRUTH = json.loads(
    (FIXTURES / "repair-estimate.ground-truth.json").read_text(encoding="utf-8")
)


def _field_payloads(*, amount: int | float = 1200.0) -> list[dict]:
    fields = []
    for name in FIELD_NAMES:
        value = GROUND_TRUTH["fields"][name]
        if name == "amount_eur":
            value = amount
        raw_text = None
        if value is not None:
            raw_text = "1200 EUR" if name == "amount_eur" else str(value)
        fields.append(
            {
                "field_name": name,
                "value": value,
                "raw_text": raw_text,
                "page_number": 1 if value is not None else None,
                "confidence": 0.92,
            }
        )
    return fields


def _document_response(*, is_scanned: bool = False, amount: int | float = 1200.0) -> str:
    return json.dumps(
        {
            "document_type": "repair_estimate",
            "is_scanned": is_scanned,
            "fields": _field_payloads(amount=amount),
            "page_numbers": [1],
            "warnings": [],
        }
    )


def _image_document_fields(*, amount: int | float = 1200.0) -> list[dict]:
    return [
        {
            "field_name": name,
            "value": payload["value"],
            "raw_text": payload["raw_text"],
            "confidence": payload["confidence"],
        }
        for name, payload in (
            (item["field_name"], item) for item in _field_payloads(amount=amount)
        )
    ]


def _response(text: str, *, tokens: dict | None = None) -> SimpleNamespace:
    usage = None if tokens is None else SimpleNamespace(model_dump=lambda **_: tokens)
    return SimpleNamespace(text=text, usage_metadata=usage)


def _client(text: str, *, tokens: dict | None = None) -> Mock:
    return Mock(model=MODEL, generate=Mock(return_value=_response(text, tokens=tokens)))


@pytest.mark.parametrize(
    ("filename", "is_scanned"),
    [
        ("repair-estimate-native.pdf", False),
        ("repair-estimate-scanned.pdf", True),
    ],
)
def test_gemini_pdf_backend_handles_native_and_scanned_pdf(filename, is_scanned):
    client = _client(
        _document_response(is_scanned=is_scanned, amount=1200),
        tokens={"prompt_token_count": 321, "candidates_token_count": 89},
    )
    output = GeminiPDFAnalysisBackend(client).analyze(
        FIXTURES / filename,
        source_ref=filename,
    )

    assert isinstance(output, PDFAnalysisOutput)
    assert output.status == "extracted"
    assert output.is_scanned is is_scanned
    assert next(f.value for f in output.extracted_fields if f.field_name == "amount_eur") == 1200
    assert output.extraction_metadata["token_usage"] == {
        "prompt_token_count": 321,
        "candidates_token_count": 89,
    }
    assert output.extraction_metadata["elapsed_seconds"] >= 0
    assert output.extraction_metadata["absent_fields"] == [
        "insurance_company",
        "claim_reference",
        "insured_person",
        "driver",
        "registration_number",
        "accident_date",
        "accident_location",
    ]
    assert output.extracted_fields[0].source_ref.startswith(f"{filename}#page=1#")
    assert output.page_references[0].source_ref == f"{filename}#page=1"
    assert client.generate.call_args.kwargs["response_schema"] is GeminiPDFObservation
    image_part = client.generate.call_args.args[0][1]
    assert image_part.inline_data.mime_type == "application/pdf"


def test_gemini_pdf_backend_rejects_invalid_structured_output(tmp_path):
    pdf = tmp_path / "bad.pdf"
    pdf.write_bytes(b"%PDF-1.4\nsynthetic")
    client = _client(
        '{"document_type":"repair_estimate"}',
        tokens={"prompt_token_count": 10, "candidates_token_count": 4},
    )

    output = GeminiPDFAnalysisBackend(client).analyze(pdf, source_ref=pdf.name)

    assert output.status == "failed"
    assert output.extracted_fields == []
    assert output.errors == ["Gemini returned an invalid structured PDF response."]
    assert output.extraction_metadata["token_usage"] == {
        "prompt_token_count": 10,
        "candidates_token_count": 4,
    }
    assert output.extraction_metadata["structured_validation_errors"]


def test_gemini_pdf_backend_checks_file_before_network(tmp_path):
    pdf = tmp_path / "oversized.pdf"
    pdf.write_bytes(b"%PDF-1.4\n" + b"x" * 20)
    client = _client(_document_response())

    output = GeminiPDFAnalysisBackend(client, max_input_bytes=10).analyze(
        pdf,
        source_ref=pdf.name,
    )

    assert output.status == "failed"
    assert "size limit" in output.errors[0]
    client.generate.assert_not_called()


def test_gemini_image_router_distinguishes_document_from_vehicle_damage():
    document_client = _client(
        json.dumps(
            {
                "content_type": "document",
                "document_type": "repair_estimate",
                "document_fields": _image_document_fields(amount=1200),
                "warnings": [],
                "damage_detected": None,
                "damage_type": None,
                "vehicle_zone": None,
                "severity": None,
                "confidence": 0.91,
                "bounding_boxes": [],
                "summary": None,
            }
        ),
        tokens={"prompt_token_count": 201, "candidates_token_count": 45},
    )
    document = GeminiImageRouter(document_client).analyze(
        FIXTURES / "repair-estimate.png",
        source_ref="repair-estimate.png",
    )

    assert document.document_output is not None
    assert document.image_output is None
    assert document.document_output.extracted_fields[0].page_number == 1
    assert document.document_output.extracted_fields[0].source_ref.startswith(
        "repair-estimate.png#page=1#"
    )
    assert document.document_output.extraction_metadata["token_usage"] == {
        "prompt_token_count": 201,
        "candidates_token_count": 45,
    }
    assert document_client.generate.call_args.kwargs["response_schema"] is GeminiImageObservation
    assert document_client.generate.call_args.args[0][1].inline_data.mime_type == "image/png"
    evidences, issues = EvidenceAdapter().adapt_pdf(document.document_output)
    assert any(e.source_ref.endswith("#amount_eur") for e in evidences)
    assert issues

    damage_client = _client(
        json.dumps(
            {
                "content_type": "vehicle_damage",
                "document_type": None,
                "document_fields": [],
                "warnings": [],
                "damage_detected": True,
                "damage_type": "impact",
                "vehicle_zone": "pare-chocs avant",
                "severity": "moderate",
                "confidence": 0.88,
                "bounding_boxes": [],
                "summary": "Dommage visible sur le pare-chocs avant.",
            }
        )
    )
    damage = GeminiImageRouter(damage_client).analyze(
        FIXTURES / "repair-estimate.png",
        source_ref="vehicle-damage.png",
    )

    assert damage.image_output is not None
    assert damage.document_output is None
    assert isinstance(damage.image_output, ImageAnalysisOutput)
    assert damage.image_output.status == "analyzed"
    damage_evidence, _ = EvidenceAdapter().adapt_image(damage.image_output)
    assert damage_evidence[0].attributes["damage_type"] == "impact"


def test_gemini_image_router_rejects_invalid_document_evidence():
    fields = _image_document_fields()
    fields = [
        {**field, "value": "2026-99-99"}
        if field["field_name"] == "estimate_date"
        else field
        for field in fields
    ]
    client = _client(
        json.dumps(
            {
                "content_type": "document",
                "document_type": "repair_estimate",
                "document_fields": fields,
                "warnings": [],
                "damage_detected": None,
                "damage_type": None,
                "vehicle_zone": None,
                "severity": None,
                "confidence": 0.9,
                "bounding_boxes": [],
                "summary": None,
            }
        )
    )

    output = GeminiImageRouter(client).analyze(
        FIXTURES / "repair-estimate.png",
        source_ref="repair-estimate.png",
    )

    assert output.image_output is not None
    assert output.image_output.status == "uncertain"
    assert "failed evidence validation" in output.image_output.warnings[0]


def test_gemini_image_router_records_safe_diagnostics_for_invalid_response():
    client = _client(
        '{"content_type":"document"}',
        tokens={"prompt_token_count": 15, "candidates_token_count": 3},
    )

    output = GeminiImageRouter(client).analyze(
        FIXTURES / "repair-estimate.png",
        source_ref="repair-estimate.png",
    )

    assert output.image_output is not None
    metadata = output.image_output.extraction_metadata
    assert metadata["token_usage"] == {
        "prompt_token_count": 15,
        "candidates_token_count": 3,
    }
    assert metadata["elapsed_seconds"] >= 0
    errors = metadata["structured_validation_errors"]
    assert errors
    assert all("input" not in error for error in errors)
    assert all("message" in error for error in errors)


def test_gemini_document_image_reaches_decision_with_resolvable_citations():
    claim = load_synthetic_claim("CLM-SYN-001", CLAIMS, POLICIES)
    image_attachment = AttachmentRef(
        attachment_type="image",
        original_path="repair-estimate.png",
        resolved_path=FIXTURES / "repair-estimate.png",
        exists=True,
        filename="repair-estimate.png",
    )
    claim = claim.model_copy(update={"attachments": [image_attachment]})
    client = _client(
        json.dumps(
            {
                "content_type": "document",
                "document_type": "repair_estimate",
                "document_fields": _image_document_fields(),
                "warnings": [],
                "damage_detected": None,
                "damage_type": None,
                "vehicle_zone": None,
                "severity": None,
                "confidence": 0.9,
                "bounding_boxes": [],
                "summary": None,
            }
        )
    )
    orchestrator = AgentOrchestrator(
        pdf_agent=PDFAnalysisAgent(),
        document_image_router=GeminiImageRouter(client),
    )

    result = orchestrator.run_multimodal_decision_from_claim(
        claim,
        contract_path=CONTRACT,
    )

    store = result.analysis.analysis.evidence_store
    estimate = next(
        evidence for evidence in store.evidences if evidence.evidence_id == "ev-pdf-estimate-amount"
    )
    assert result.analysis.validation_passed is True
    assert estimate.source_ref == "repair-estimate.png#page=1#amount_eur"
    assert estimate.evidence_id in result.decision.evidence_citations
    assert set(result.decision.clause_citations) <= set(parse_contract_clauses(CONTRACT))
    evaluator_record = result.evaluator_record()
    assert evaluator_record["evidence_citations"] == result.decision.evidence_citations
    assert evaluator_record["clause_citations"] == result.decision.clause_citations
