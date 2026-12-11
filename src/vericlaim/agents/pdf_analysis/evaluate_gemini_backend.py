"""Bounded live evaluation of Gemini extraction on the synthetic fixtures."""

import argparse
import json
from pathlib import Path
from typing import Any

from vericlaim.agents.pdf_analysis.agent import PDFAnalysisAgent
from vericlaim.agents.pdf_analysis.evaluate_image import compare
from vericlaim.agents.pdf_analysis.gemini_backend import (
    GeminiImageRouter,
    GeminiPDFAnalysisBackend,
    RoutedImageAnalysis,
)
from vericlaim.agents.pdf_analysis.gemini_client import GeminiClient, GeminiConfig
from vericlaim.agents.pdf_analysis.interfaces import OCRBackend
from vericlaim.decision import parse_contract_clauses
from vericlaim.ingestion import load_synthetic_claim
from vericlaim.orchestration import AgentOrchestrator
from vericlaim.schemas.multimodal_contracts import PDFAnalysisOutput
from vericlaim.schemas.claim import AttachmentRef


class _CapturedPDFBackend:
    """Reuses a real extraction result in the orchestrator without another API call."""

    parser_name = "captured-gemini-result"
    parser_version = "1"

    def __init__(self, output: PDFAnalysisOutput) -> None:
        self._output = output

    def supports_extension(self, extension: str) -> bool:
        return extension.lower() == ".pdf"

    def analyze(
        self,
        document_path: Path,
        *,
        source_ref: str,
        ocr_backend: OCRBackend | None = None,
    ) -> PDFAnalysisOutput:
        del document_path, ocr_backend
        if source_ref != self._output.source_ref:
            raise ValueError("Captured extraction source does not match the claim attachment.")
        return self._output


def _predicted_fields(output: PDFAnalysisOutput | None) -> dict[str, Any]:
    if output is None:
        return {}
    return {field.field_name: field.value for field in output.extracted_fields}


def _load_ground_truth(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["fields"]


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output_file:
        output_file.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _decision_from_captured_pdf(
    pdf_output: PDFAnalysisOutput,
    *,
    pdf_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    claims_path = repo_root / "data/synthetic-dataset/claims.json"
    policies_path = repo_root / "data/synthetic-dataset/policies.json"
    contract_path = repo_root / "data/synthetic-dataset/contracts/auto-policy-synthetic.md"
    claim = load_synthetic_claim("CLM-SYN-001", claims_path, policies_path)
    attachment = AttachmentRef(
        attachment_type="pdf",
        original_path=pdf_path.name,
        resolved_path=pdf_path,
        exists=True,
        filename=pdf_path.name,
    )
    claim = claim.model_copy(update={"attachments": [attachment]})
    result = AgentOrchestrator(
        pdf_agent=PDFAnalysisAgent(backend=_CapturedPDFBackend(pdf_output))
    ).run_multimodal_decision_from_claim(claim, contract_path=contract_path)

    clauses = parse_contract_clauses(contract_path)
    evidence_ids = {
        evidence.evidence_id
        for evidence in result.analysis.analysis.evidence_store.evidences
    }
    if not set(result.decision.evidence_citations) <= evidence_ids:
        raise ValueError("Decision contains unresolved EvidenceStore citations.")
    if not set(result.decision.clause_citations) <= set(clauses):
        raise ValueError("Decision contains unresolved contract-clause citations.")
    return result.evaluator_record()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate two synthetic Gemini extractions and reuse the PDF result in a decision."
    )
    parser.add_argument(
        "--confirm-free-tier",
        action="store_true",
        help="Confirm that the configured AI Studio project is Free Tier without billing enabled.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/gemini-phase3.json"),
    )
    parser.add_argument(
        "--decision-output",
        type=Path,
        default=Path("results/gemini-example-decision.json"),
    )
    args = parser.parse_args()
    if not args.confirm_free_tier:
        parser.error("Verify the AI Studio Free Tier and pass --confirm-free-tier before network calls.")

    repo_root = Path(__file__).resolve().parents[4]
    output_path = args.output if args.output.is_absolute() else repo_root / args.output
    decision_path = (
        args.decision_output
        if args.decision_output.is_absolute()
        else repo_root / args.decision_output
    )
    if output_path.exists() or decision_path.exists():
        parser.error("Refusing to overwrite an existing evaluation or decision result.")
    if output_path.resolve() == decision_path.resolve():
        parser.error("Evaluation and decision output paths must be different.")

    fixtures = repo_root / "tests/fixtures"
    image_path = fixtures / "repair-estimate.png"
    pdf_path = fixtures / "repair-estimate-scanned.pdf"
    image_truth_path = fixtures / "repair-estimate.ground-truth.json"
    pdf_truth_path = fixtures / "repair-estimate-scanned.ground-truth.json"

    with GeminiClient(GeminiConfig.from_env()) as client:
        image_result: RoutedImageAnalysis = GeminiImageRouter(client).analyze(
            image_path,
            source_ref=image_path.name,
        )
        pdf_result = GeminiPDFAnalysisBackend(client).analyze(
            pdf_path,
            source_ref=pdf_path.name,
        )

    image_document = image_result.document_output
    image_evaluation = compare(
        _load_ground_truth(image_truth_path),
        _predicted_fields(image_document),
    )
    pdf_evaluation = compare(
        _load_ground_truth(pdf_truth_path),
        _predicted_fields(pdf_result),
    )
    report: dict[str, Any] = {
        "scope": (
            "One synthetic document image and one synthetic scanned PDF; "
            "feasibility results only, not representative performance."
        ),
        "model": client.model,
        "api_calls": 2,
        "image": {
            "source": "tests/fixtures/repair-estimate.png",
            "document_route_selected": image_document is not None,
            "extraction": (
                image_document.model_dump(mode="json")
                if image_document is not None
                else image_result.model_dump(mode="json")
            ),
            "evaluation": image_evaluation,
        },
        "scanned_pdf": {
            "source": "tests/fixtures/repair-estimate-scanned.pdf",
            "extraction": pdf_result.model_dump(mode="json"),
            "evaluation": pdf_evaluation,
        },
    }
    decision_record = None
    if pdf_result.status not in {"failed", "unsupported", "scanned_ocr_required", "empty"}:
        decision_record = _decision_from_captured_pdf(
            pdf_result,
            pdf_path=pdf_path,
            repo_root=repo_root,
        )
        report["decision"] = decision_record
    else:
        report["decision_error"] = (
            "Decision not run because the PDF extraction did not provide usable evidence."
        )

    _write_new_json(output_path, report)
    if decision_record is not None:
        _write_new_json(decision_path, decision_record)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if image_document is not None and decision_record is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
