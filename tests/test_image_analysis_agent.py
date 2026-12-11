"""Tests isolés pour ImageAnalysisAgent (propriété Salim — hors ligne, aucun modèle lourd)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from vericlaim.agents.image_analysis import (
    BoundingBox,
    ImageAnalysisAgent,
    ImageAnalysisConfig,
    ImageAnalysisOutput,
    PretrainedDamageBackend,
)
from vericlaim.ingestion import load_synthetic_claim

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMG = REPO_ROOT / "data" / "sample-claim" / "damage-left-side.svg"
SYN_CLAIMS = REPO_ROOT / "data" / "synthetic-dataset" / "claims.json"
SYN_POLICIES = REPO_ROOT / "data" / "synthetic-dataset" / "policies.json"


class MockCVBackend:
    """Backend simulé représentant un détecteur CV raster interchangeable."""

    model_name = "mock-automotive-yolo"
    model_version = "0.9-test"

    def __init__(self, *, confidence: float = 0.88) -> None:
        self._confidence = confidence

    def supports_extension(self, extension: str) -> bool:
        return extension.lower() in {".jpg", ".jpeg", ".png"}

    def analyze(self, image_path: Path, *, source_ref: str) -> ImageAnalysisOutput:
        return ImageAnalysisOutput(
            source_ref=source_ref,
            detected_damage=True,
            damage_type="dent_and_scratch",
            vehicle_zone="portiere avant gauche",
            severity="moderate",
            confidence=self._confidence,
            bounding_boxes=[
                BoundingBox(
                    x_min=10.0,
                    y_min=20.0,
                    x_max=110.0,
                    y_max=95.0,
                    label="front_left_door_dent",
                    confidence=self._confidence,
                )
            ],
            status="analyzed",
            is_synthetic_fixture=False,
            model_name=self.model_name,
            model_version=self.model_version,
            summary=f"Dommage détecté sur {source_ref}.",
            extraction_metadata={"image_format": "jpeg"},
        )


class FailingCVBackend(MockCVBackend):
    def analyze(self, image_path: Path, *, source_ref: str) -> ImageAnalysisOutput:
        raise RuntimeError("model weights unavailable")


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class FakeBoxes:
    xyxy = FakeTensor([[11.0, 22.0, 111.0, 122.0], [160.0, 30.0, 240.0, 100.0]])
    conf = FakeTensor([0.91, 0.74])
    cls = FakeTensor([0, 1])


class FakeMasks:
    data = FakeTensor([[[True]], [[True]]])


class FakeResult:
    boxes = FakeBoxes()
    masks = FakeMasks()
    names = {0: "dent", 1: "scratch"}


class FakePretrainedModel:
    def predict(self, *, source: str, conf: float, verbose: bool):
        assert source.endswith(".jpg")
        assert conf == 0.4
        assert verbose is False
        return [FakeResult()]


class FakeEmptyPretrainedModel:
    def predict(self, *, source: str, conf: float, verbose: bool):
        return []


def test_image_contract_validation_and_bounds():
    with pytest.raises(ValidationError):
        BoundingBox(x_min=50.0, y_min=10.0, x_max=20.0, y_max=40.0, label="dent", confidence=0.8)

    with pytest.raises(ValidationError):
        ImageAnalysisOutput(
            source_ref="img.jpg",
            detected_damage=True,
            confidence=0.8,
            status="no_damage_detected",
            model_name="m",
            model_version="1",
            summary="Incohérent.",
        )

    with pytest.raises(ValidationError):
        ImageAnalysisOutput(
            source_ref="img.jpg",
            detected_damage=True,
            confidence=0.8,
            status="unsupported",
            model_name="m",
            model_version="1",
            summary="Ne doit pas fabriquer une détection.",
        )


def test_svg_fixture_detected_damage_and_no_damage():
    agent = ImageAnalysisAgent()

    res_dmg = agent.analyze(SAMPLE_IMG, source_ref="damage-left-side.svg")
    assert res_dmg.status == "analyzed"
    assert res_dmg.detected_damage is True
    assert res_dmg.is_synthetic_fixture is True
    assert res_dmg.vehicle_zone == "portiere avant gauche"
    assert res_dmg.confidence > 0.5

    front_no_damage_img = load_synthetic_claim("CLM-SYN-002", SYN_CLAIMS, SYN_POLICIES).image_attachments[0].resolved_path
    res_clean = agent.analyze(front_no_damage_img, source_ref="damage-front-bumper.svg")
    assert res_clean.status == "no_damage_detected"
    assert res_clean.detected_damage is False
    assert res_clean.severity == "none"


def test_missing_image_and_unsupported_raster_without_cv_model(tmp_path):
    agent = ImageAnalysisAgent()

    missing = agent.analyze(tmp_path / "missing.jpg")
    assert missing.status == "failed"
    assert missing.detected_damage is None
    assert missing.bounding_boxes == []
    assert missing.error_message is not None

    jpg = tmp_path / "photo.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    unsupported = agent.analyze(jpg, source_ref="photo.jpg")
    assert unsupported.status == "unsupported"
    assert unsupported.detected_damage is None
    assert unsupported.confidence == 0.0
    assert unsupported.bounding_boxes == []


def test_low_confidence_prediction_downgraded_to_uncertain(tmp_path):
    jpg = tmp_path / "blurry.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0blurry")

    agent = ImageAnalysisAgent(
        backend=MockCVBackend(confidence=0.35),
        config=ImageAnalysisConfig(low_confidence_threshold=0.5),
    )
    out = agent.analyze(jpg, source_ref="blurry.jpg")
    assert out.status == "uncertain"
    assert out.is_synthetic_fixture is False
    assert len(out.bounding_boxes) == 1
    assert any("inférieure au seuil" in w for w in out.warnings)


def test_backend_failure_is_returned_as_traceable_structured_output(tmp_path):
    jpg = tmp_path / "photo.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")

    out = ImageAnalysisAgent(backend=FailingCVBackend()).analyze(jpg, source_ref="photo.jpg")

    assert out.status == "failed"
    assert out.detected_damage is None
    assert out.bounding_boxes == []
    assert out.confidence == 0.0
    assert out.error_message == "RuntimeError: model weights unavailable"


def test_pretrained_backend_keeps_real_damage_boxes_scores_and_unknown_zone(tmp_path):
    image = tmp_path / "vehicle.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    weights = tmp_path / "damage-model.pt"
    weights.write_bytes(b"trusted-local-weights-placeholder")

    backend = PretrainedDamageBackend(
        weights,
        model_name="cardd-segmentation",
        model_version="test-1",
        inference_confidence=0.4,
        model_loader=lambda path: FakePretrainedModel(),
    )
    output = ImageAnalysisAgent(
        backend=backend,
        config=ImageAnalysisConfig(low_confidence_threshold=0.5),
    ).analyze(image, source_ref="vehicle.jpg")

    assert output.status == "analyzed"
    assert output.is_synthetic_fixture is False
    assert output.detected_damage is True
    assert output.vehicle_zone == "zone non identifiee"
    assert output.damage_type == "multiple_damage_types"
    assert output.confidence == 0.91
    assert [box.label for box in output.bounding_boxes] == ["dent", "scratch"]
    assert [box.confidence for box in output.bounding_boxes] == [0.91, 0.74]
    assert output.extraction_metadata["mask_count"] == 2


def test_pretrained_backend_missing_weights_is_a_traceable_failure(tmp_path):
    image = tmp_path / "vehicle.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    backend = PretrainedDamageBackend(tmp_path / "missing.pt")

    output = ImageAnalysisAgent(backend=backend).analyze(image, source_ref="vehicle.jpg")

    assert output.status == "failed"
    assert output.detected_damage is None
    assert "Poids de modèle introuvables" in (output.error_message or "")


def test_pretrained_backend_does_not_fabricate_a_no_damage_confidence(tmp_path):
    image = tmp_path / "vehicle.jpg"
    image.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    weights = tmp_path / "damage-model.pt"
    weights.write_bytes(b"trusted-local-weights-placeholder")
    backend = PretrainedDamageBackend(
        weights,
        inference_confidence=0.4,
        model_loader=lambda path: FakeEmptyPretrainedModel(),
    )

    output = ImageAnalysisAgent(backend=backend).analyze(image, source_ref="vehicle.jpg")

    assert output.status == "uncertain"
    assert output.detected_damage is False
    assert output.confidence == 0.0
    assert "ne fournit pas de score" in output.warnings[0]


def test_image_agent_has_no_coupling_to_reasoning_or_orchestration():
    import vericlaim.agents.image_analysis.agent as img_mod
    import vericlaim.agents.image_analysis.svg_backend as svg_mod

    for path in (Path(img_mod.__file__), Path(svg_mod.__file__)):
        text = path.read_text(encoding="utf-8")
        assert "agents.generator" not in text
        assert "agents.reflection" not in text
        assert "orchestration" not in text
        assert "validation" not in text
