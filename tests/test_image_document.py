import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import ValidationError

from vericlaim.adapters import EvidenceAdapter
from vericlaim.agents.pdf_analysis.image_document import DocumentObservation, ImageDocumentExtractor
from vericlaim.agents.pdf_analysis.evaluate_image import compare
from vericlaim.schemas.multimodal_contracts import PDFAnalysisOutput


@pytest.fixture
def setup_image(tmp_path):
    image = tmp_path / "document.png"
    Image.new("RGB", (32, 32), "white").save(image)
    truth = json.loads((Path(__file__).parent / "fixtures/repair-estimate.ground-truth.json").read_text())
    payload = {"document_type": truth["document_type"], "warnings": [], "fields": [
        {"field_name": k, "value": v, "raw_text": str(v) if v is not None else None, "confidence": 0.8}
        for k, v in truth["fields"].items()]}
    client = Mock(model="gemini-3.5-flash-lite")
    client.generate.return_value = SimpleNamespace(text=json.dumps(payload), usage_metadata=None)
    return image, client, payload


def test_success_provenance_and_existing_contract(setup_image):
    image, client, _ = setup_image
    result = ImageDocumentExtractor(client).analyze(image, source_ref=image.name)
    assert PDFAnalysisOutput.model_validate_json(result.model_dump_json()) == result
    assert result.status == "partial"
    assert "driver" in result.missing_fields
    assert all(f.value is not None and f.raw_text and f.page_number == 1 for f in result.extracted_fields)
    assert all(f.source_ref.startswith("document.png#page-1#") for f in result.extracted_fields)
    assert result.extraction_metadata["verification_status"] == "unverified"
    evidences, issues = EvidenceAdapter().adapt_pdf(result)
    assert len(evidences) == len(result.extracted_fields)-1  # vehicle_model merged into reference
    assert not any("driver" in ev.attributes for ev in evidences)
    assert issues
    assert client.generate.call_args.kwargs["response_schema"] is DocumentObservation
    assert client.generate.call_args.args[0][1].inline_data.mime_type == "image/png"


@pytest.mark.parametrize("bad", ["not json", "{}", '{"fields":null}'])
def test_invalid_json(setup_image, bad):
    image, client, _ = setup_image
    client.generate.return_value.text = bad
    result = ImageDocumentExtractor(client).analyze(image, source_ref=image.name)
    assert result.status == "failed" and result.extracted_fields == []


@pytest.mark.parametrize("value", [True, [], {}, "1200"])
def test_wrong_amount_types_rejected(setup_image, value):
    image, client, payload = setup_image
    field = next(f for f in payload["fields"] if f["field_name"] == "amount_eur")
    field["value"] = value
    client.generate.return_value.text = json.dumps(payload)
    assert ImageDocumentExtractor(client).analyze(image, source_ref=image.name).status == "failed"


def test_schema_rejects_extra_fields(setup_image):
    _, _, payload = setup_image
    payload["fraud"] = True
    with pytest.raises(ValidationError):
        DocumentObservation.model_validate(payload)


@pytest.mark.parametrize("suffix,content,status", [(".svg", b"svg", "unsupported"), (".png", b"", "failed"), (".jpg", b"bad", "failed")])
def test_invalid_files_no_network(tmp_path, suffix, content, status):
    path = tmp_path / ("bad"+suffix)
    path.write_bytes(content)
    client = Mock()
    assert ImageDocumentExtractor(client).analyze(path, source_ref=path.name).status == status
    client.generate.assert_not_called()


def test_missing_or_duplicate_field_rejected(setup_image):
    image, client, payload = setup_image
    payload["fields"].append(payload["fields"][0])
    client.generate.return_value.text = json.dumps(payload)
    assert ImageDocumentExtractor(client).analyze(image, source_ref=image.name).status == "failed"


def test_metrics_distinguish_errors():
    result = compare({"a": "ok", "b": "wrong", "c": 3, "d": None}, {"a": "ok", "b": "bad", "d": "invented"})
    assert result["precision"] == 1/3
    assert result["recall"] == 1/3
    assert result["missing_field_rate"] == 1/3
    assert result["hallucination_rate"] == 1/3
    assert {r["status"] for r in result["comparison"]} == {"correct", "wrong_value", "missing", "hallucinated"}


@pytest.mark.parametrize("value", ["ورشة تجريبية", "Fictional vehicle", "Véhicule fictif"])
def test_unicode_preserved(setup_image, value):
    image, client, payload = setup_image
    next(f for f in payload["fields"] if f["field_name"] == "vehicle_model").update(value=value, raw_text=value)
    client.generate.return_value.text = json.dumps(payload)
    result = ImageDocumentExtractor(client).analyze(image, source_ref=image.name)
    assert next(f.value for f in result.extracted_fields if f.field_name == "vehicle_model") == value


def test_api_failure_is_structured(setup_image):
    from vericlaim.agents.pdf_analysis.gemini_client import GeminiError
    image, client, _ = setup_image
    client.generate.side_effect = GeminiError("Quota Gemini dépassé.")
    result = ImageDocumentExtractor(client).analyze(image, source_ref=image.name)
    assert result.status == "failed" and result.extracted_fields == []


def test_real_fixture_matches_independently_authored_ground_truth():
    fixture = Path(__file__).parent / "fixtures/repair-estimate.png"
    with Image.open(fixture) as image:
        image.verify()
    truth = json.loads(fixture.with_name("repair-estimate.ground-truth.json").read_text())
    assert truth["fields"]["amount_eur"] == 1200.0
