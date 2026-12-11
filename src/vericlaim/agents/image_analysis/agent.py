"""Agent d'analyse visuelle autonome (propriété Salim — zéro décision couverture/fraude)."""

from pathlib import Path

from vericlaim.agents.image_analysis.interfaces import ImageAnalysisBackend
from vericlaim.agents.image_analysis.models import ImageAnalysisConfig
from vericlaim.agents.image_analysis.svg_backend import SVGFixtureImageBackend
from vericlaim.schemas.multimodal_contracts import ImageAnalysisOutput


class ImageAnalysisAgent:
    """Orchestre l'analyse d'une image de sinistre via un backend CV interchangeable."""

    def __init__(
        self,
        backend: ImageAnalysisBackend | None = None,
        config: ImageAnalysisConfig | None = None,
    ) -> None:
        self._backend: ImageAnalysisBackend = backend or SVGFixtureImageBackend()
        self._config = config or ImageAnalysisConfig()

    def analyze(
        self,
        image_path: Path | str,
        *,
        source_ref: str | None = None,
    ) -> ImageAnalysisOutput:
        path = Path(image_path)
        ref = source_ref or path.name

        if not path.exists() or not path.is_file():
            return ImageAnalysisOutput(
                source_ref=ref,
                detected_damage=None,
                vehicle_zone="zone non identifiee",
                severity="unknown",
                confidence=0.0,
                bounding_boxes=[],
                status="failed",
                is_synthetic_fixture=False,
                model_name=self._backend.model_name,
                model_version=self._backend.model_version,
                summary=f"Fichier image introuvable : {ref}.",
                error_message="Image file not found.",
            )

        ext = path.suffix.lower()
        if ext == ".svg" and not self._config.allow_svg_fixtures:
            return ImageAnalysisOutput(
                source_ref=ref,
                detected_damage=None,
                vehicle_zone="zone non identifiee",
                severity="unknown",
                confidence=0.0,
                bounding_boxes=[],
                status="unsupported",
                is_synthetic_fixture=True,
                model_name=self._backend.model_name,
                model_version=self._backend.model_version,
                summary=f"Fixtures SVG désactivées par configuration pour {ref}.",
                error_message="SVG fixtures disabled.",
            )

        if not self._backend.supports_extension(ext):
            return ImageAnalysisOutput(
                source_ref=ref,
                detected_damage=None,
                vehicle_zone="zone non identifiee",
                severity="unknown",
                confidence=0.0,
                bounding_boxes=[],
                status="unsupported",
                is_synthetic_fixture=False,
                model_name=self._backend.model_name,
                model_version=self._backend.model_version,
                summary=(
                    f"Format d'image non supporté par {self._backend.model_name} ({ext or 'sans extension'}) : "
                    "aucune détection fabriquée."
                ),
                error_message=f"Unsupported image extension: {ext}",
                extraction_metadata={"extension": ext},
            )

        try:
            result = self._backend.analyze(path, source_ref=ref)
        except Exception as exc:  # Le modèle externe ne doit jamais interrompre l'orchestrateur.
            return ImageAnalysisOutput(
                source_ref=ref,
                detected_damage=None,
                vehicle_zone="zone non identifiee",
                severity="unknown",
                confidence=0.0,
                bounding_boxes=[],
                status="failed",
                is_synthetic_fixture=ext == ".svg",
                model_name=self._backend.model_name,
                model_version=self._backend.model_version,
                summary=f"Échec contrôlé du backend d'analyse d'image : {ref}.",
                error_message=f"{type(exc).__name__}: {exc}",
                extraction_metadata={"extension": ext},
            )
        if (
            result.status in ("analyzed", "no_damage_detected")
            and result.confidence < self._config.low_confidence_threshold
        ):
            warnings = list(result.warnings)
            warnings.append(
                f"Confiance ({result.confidence:.2f}) inférieure au seuil "
                f"({self._config.low_confidence_threshold:.2f}) : prédiction classée incertaine."
            )
            return result.model_copy(update={"status": "uncertain", "warnings": warnings})

        return result
