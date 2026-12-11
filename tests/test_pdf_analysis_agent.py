"""Tests isolés pour PDFAnalysisAgent (propriété Salim — hors ligne)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from vericlaim.agents.pdf_analysis import PDFAnalysisAgent, PDFAnalysisOutput, PDFPageReference

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_ESTIMATE = REPO_ROOT / "data" / "sample-claim" / "repair-estimate.txt"


class MockOCRBackend:
    ocr_name = "mock-tesseract-ocr"
    ocr_version = "5.0-test"

    def extract_text(self, pdf_path: Path) -> tuple[str, list[PDFPageReference], float]:
        text = (
            "Reference: DEV-OCR-42\n"
            "Zone: pare-chocs avant\n"
            "Montant total TTC: 1250 EUR\n"
            "Date du devis: 2026-11-22\n"
        )
        pages = [PDFPageReference(page_number=1, section="ocr", source_ref=f"{pdf_path.name}#page=1")]
        return text, pages, 0.82


class FailingOCRBackend(MockOCRBackend):
    def extract_text(self, pdf_path: Path) -> tuple[str, list[PDFPageReference], float]:
        raise RuntimeError("OCR engine unavailable")


def _build_minimal_native_pdf(text_lines: list[str]) -> bytes:
    commands = "\n".join(f"BT ({line}) Tj ET" for line in text_lines)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length "
        + str(len(commands)).encode("ascii")
        + b" >>\nstream\n"
        + commands.encode("latin-1")
        + b"\nendstream\nendobj\n%%EOF\n"
    )


def _build_two_page_native_pdf(first_page: list[str], second_page: list[str]) -> bytes:
    first_commands = "\n".join(f"BT ({line}) Tj ET" for line in first_page)
    second_commands = "\n".join(f"BT ({line}) Tj ET" for line in second_page)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length "
        + str(len(first_commands)).encode("ascii")
        + b" >>\nstream\n"
        + first_commands.encode("latin-1")
        + b"\nendstream\nendobj\n"
        b"5 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>\nendobj\n"
        b"6 0 obj\n<< /Length "
        + str(len(second_commands)).encode("ascii")
        + b" >>\nstream\n"
        + second_commands.encode("latin-1")
        + b"\nendstream\nendobj\n%%EOF\n"
    )


def test_pdf_contract_validation_rules():
    with pytest.raises(ValidationError):
        PDFAnalysisOutput(
            source_ref="doc.pdf",
            extracted_fields=[
                {
                    "field_name": "amount_eur",
                    "value": 500,
                    "confidence": 0.9,
                    "source_ref": "doc.pdf#p1",
                }
            ],
            confidence=0.9,
            status="failed",
            parser_name="p",
            parser_version="1",
        )


def test_extracts_synthetic_repair_estimate_with_provenance():
    agent = PDFAnalysisAgent()
    out = agent.analyze(SAMPLE_ESTIMATE, source_ref="repair-estimate.txt")

    assert out.status == "extracted"
    assert out.document_type == "repair_estimate"
    assert out.missing_fields == []
    assert out.ocr_applied is False
    assert len(out.page_references) == 1
    by_name = {f.field_name: f for f in out.extracted_fields}
    assert by_name["amount_eur"].value == 1850.0
    assert by_name["estimate_date"].value == "2026-11-18"
    assert by_name["reference"].source_ref == "repair-estimate.txt#Reference"


def test_distinguishes_partial_missing_fields_from_failures(tmp_path):
    partial_txt = tmp_path / "partial.txt"
    partial_txt.write_text("Reference: DEV-PARTIAL-1\nZone: capot\n", encoding="utf-8")

    agent = PDFAnalysisAgent()
    out = agent.analyze(partial_txt, source_ref="partial.txt")
    assert out.status == "partial"
    assert "amount_eur" in out.missing_fields
    assert "estimate_date" in out.missing_fields
    assert len(out.extracted_fields) == 2

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    assert agent.analyze(empty_pdf).status == "empty"

    missing = agent.analyze(tmp_path / "does-not-exist.pdf")
    assert missing.status == "failed"

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"NOT_A_PDF_FILE_BYTES")
    corrupt_res = agent.analyze(corrupt_pdf)
    assert corrupt_res.status == "failed"
    assert corrupt_res.extracted_fields == []

    unknown_ext = tmp_path / "archive.zip"
    unknown_ext.write_bytes(b"PK\x03\x04")
    assert agent.analyze(unknown_ext).status == "unsupported"


def test_native_pdf_extraction_with_table_and_scanned_ocr_fallback(tmp_path):
    native_pdf = tmp_path / "native.pdf"
    native_pdf.write_bytes(
        _build_minimal_native_pdf(
            [
                "Reference: DEV-PDF-901",
                "Zone: aile avant droite",
                "Montant total TTC: 1450 EUR",
                "Date du devis: 2026-11-21",
                "Piece | Quantite | Prix",
                "Aile | 1 | 1450",
            ]
        )
    )
    agent = PDFAnalysisAgent()
    native_res = agent.analyze(native_pdf, source_ref="native.pdf")
    assert native_res.status == "extracted"
    assert native_res.is_scanned is False
    assert len(native_res.tables) == 1
    assert native_res.tables[0].headers == ["Piece", "Quantite", "Prix"]

    # PDF scanné sans texte natif
    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(_build_minimal_native_pdf([]))
    no_ocr = agent.analyze(scanned_pdf, source_ref="scanned.pdf")
    assert no_ocr.status == "scanned_ocr_required"
    assert no_ocr.is_scanned is True
    assert no_ocr.extracted_fields == []

    # PDF scanné avec fallback OCR
    ocr_agent = PDFAnalysisAgent(ocr_backend=MockOCRBackend())
    with_ocr = ocr_agent.analyze(scanned_pdf, source_ref="scanned.pdf")
    assert with_ocr.status == "ocr_extracted"
    assert with_ocr.is_scanned is True
    assert with_ocr.ocr_applied is True
    assert any(f.field_name == "reference" and f.value == "DEV-OCR-42" for f in with_ocr.extracted_fields)

    failed_ocr = PDFAnalysisAgent(ocr_backend=FailingOCRBackend()).analyze(
        scanned_pdf, source_ref="scanned.pdf"
    )
    assert failed_ocr.status == "failed"
    assert failed_ocr.is_scanned is True
    assert failed_ocr.ocr_applied is True
    assert failed_ocr.extracted_fields == []
    assert "OCR engine unavailable" in failed_ocr.errors[0]


def test_native_multi_page_pdf_preserves_field_and_table_page_provenance(tmp_path):
    document = tmp_path / "two-pages.pdf"
    document.write_bytes(
        _build_two_page_native_pdf(
            ["Reference: DEV-PDF-2P", "Zone: portiere arriere gauche"],
            [
                "Montant total TTC: 2375 EUR",
                "Date du devis: 2026-11-23",
                "Piece | Quantite | Prix",
                "Portiere | 1 | 2375",
            ],
        )
    )

    output = PDFAnalysisAgent().analyze(document, source_ref="two-pages.pdf")

    assert output.status == "extracted"
    by_name = {field.field_name: field for field in output.extracted_fields}
    assert by_name["reference"].page_number == 1
    assert by_name["damaged_zone"].page_number == 1
    assert by_name["amount_eur"].page_number == 2
    assert by_name["estimate_date"].page_number == 2
    assert [page.page_number for page in output.page_references] == [1, 2]
    assert len(output.tables) == 1
    assert output.tables[0].page_number == 2


def test_pdf_agent_has_no_coupling_to_reasoning_or_decisions():
    import vericlaim.agents.pdf_analysis.agent as pdf_mod
    import vericlaim.agents.pdf_analysis.document_backend as doc_mod

    for path in (Path(pdf_mod.__file__), Path(doc_mod.__file__)):
        text = path.read_text(encoding="utf-8")
        assert "agents.generator" not in text
        assert "agents.reflection" not in text
        assert "orchestration" not in text
        assert "covered" not in text
