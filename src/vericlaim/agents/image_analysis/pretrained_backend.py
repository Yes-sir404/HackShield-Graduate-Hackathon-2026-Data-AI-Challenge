"""Backend raster optionnel pour un modèle de dommages pré-entraîné local."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from vericlaim.schemas.multimodal_contracts import BoundingBox, ImageAnalysisOutput

_RASTER_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


def _as_list(value: Any) -> list[Any]:
    """Convertit les tenseurs NumPy/PyTorch ou listes en liste Python."""
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value)


def _default_model_loader(weights_path: Path) -> Any:
    """Charge Ultralytics uniquement lorsqu'un backend réel est demandé."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Le backend pré-entraîné nécessite le package optionnel 'ultralytics'. "
            "Installez-le via uv après validation de licence."
        ) from exc
    return YOLO(str(weights_path))


class PretrainedDamageBackend:
    """Adapte un modèle Ultralytics local à l'interface ImageAnalysisBackend.

    Le modèle fournit les dommages, boîtes et scores. Sans modèle de pièces
    automobile distinct, la zone reste explicitement non identifiée.
    """

    def __init__(
        self,
        weights_path: Path | str,
        *,
        model_name: str = "local-pretrained-damage-model",
        model_version: str = "unknown",
        inference_confidence: float = 0.5,
        model_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        if not model_name.strip() or not model_version.strip():
            raise ValueError("model_name et model_version doivent être non vides.")
        if not 0.0 <= inference_confidence <= 1.0:
            raise ValueError("inference_confidence doit être dans [0.0, 1.0].")
        self._weights_path = Path(weights_path)
        self.model_name = model_name
        self.model_version = model_version
        self._inference_confidence = inference_confidence
        self._model_loader = model_loader or _default_model_loader
        self._model: Any | None = None

    def supports_extension(self, extension: str) -> bool:
        return extension.lower() in _RASTER_EXTENSIONS

    def _load_model(self) -> Any:
        if not self._weights_path.is_file():
            raise FileNotFoundError(f"Poids de modèle introuvables : {self._weights_path}")
        if self._model is None:
            self._model = self._model_loader(self._weights_path)
        return self._model

    def analyze(self, image_path: Path, *, source_ref: str) -> ImageAnalysisOutput:
        model = self._load_model()
        results = model.predict(source=str(image_path), conf=self._inference_confidence, verbose=False)
        if not results:
            return self._no_damage(source_ref, image_path.suffix)

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return self._no_damage(source_ref, image_path.suffix)

        coordinates = _as_list(getattr(boxes, "xyxy", None))
        confidences = _as_list(getattr(boxes, "conf", None))
        classes = _as_list(getattr(boxes, "cls", None))
        if not coordinates:
            return self._no_damage(source_ref, image_path.suffix)
        if len(coordinates) != len(confidences) or len(coordinates) != len(classes):
            raise ValueError("Sortie de modèle incohérente : boxes/conf/classes de tailles différentes.")

        names = getattr(result, "names", {})
        detected_boxes: list[BoundingBox] = []
        labels: list[str] = []
        for index, (coords, confidence, class_id) in enumerate(
            zip(coordinates, confidences, classes, strict=True)
        ):
            if len(coords) != 4:
                raise ValueError(f"Boîte {index} invalide : quatre coordonnées sont requises.")
            label = str(names.get(int(class_id), class_id) if isinstance(names, dict) else class_id)
            labels.append(label)
            detected_boxes.append(
                BoundingBox(
                    x_min=float(coords[0]),
                    y_min=float(coords[1]),
                    x_max=float(coords[2]),
                    y_max=float(coords[3]),
                    label=label,
                    confidence=float(confidence),
                )
            )

        unique_labels = sorted(set(labels))
        damage_type = unique_labels[0] if len(unique_labels) == 1 else "multiple_damage_types"
        max_confidence = max(box.confidence for box in detected_boxes)
        masks = getattr(result, "masks", None)
        mask_count = len(_as_list(getattr(masks, "data", None))) if masks is not None else 0

        return ImageAnalysisOutput(
            source_ref=source_ref,
            detected_damage=True,
            damage_type=damage_type,
            vehicle_zone="zone non identifiee",
            severity="unknown",
            confidence=max_confidence,
            bounding_boxes=detected_boxes,
            status="analyzed",
            is_synthetic_fixture=False,
            model_name=self.model_name,
            model_version=self.model_version,
            summary=(
                f"{len(detected_boxes)} dommage(s) détecté(s) par {self.model_name} ; "
                "la pièce du véhicule n'est pas déterminée par ce modèle."
            ),
            warnings=[
                "Zone véhicule non identifiée : un modèle de pièces distinct est requis "
                "pour conclure sur front bumper, door, etc."
            ],
            extraction_metadata={
                "image_format": image_path.suffix.lower().lstrip("."),
                "detection_count": len(detected_boxes),
                "damage_types": unique_labels,
                "mask_count": mask_count,
                "weights_filename": self._weights_path.name,
            },
        )

    def _no_damage(self, source_ref: str, extension: str) -> ImageAnalysisOutput:
        return ImageAnalysisOutput(
            source_ref=source_ref,
            detected_damage=False,
            vehicle_zone="zone non identifiee",
            severity="none",
            confidence=0.0,
            bounding_boxes=[],
            status="uncertain",
            is_synthetic_fixture=False,
            model_name=self.model_name,
            model_version=self.model_version,
            summary=(
                f"Aucun dommage détecté au seuil {self._inference_confidence:.2f}, "
                "sans score fiable d'absence de dommage."
            ),
            warnings=[
                "Aucun dommage au-dessus du seuil configuré ; le modèle ne fournit "
                "pas de score d'absence de dommage."
            ],
            extraction_metadata={
                "image_format": extension.lower().lstrip("."),
                "detection_count": 0,
                "weights_filename": self._weights_path.name,
            },
        )
