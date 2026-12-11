"""Agent d'intelligence documentaire autonome (propriété Salim — zéro décision couverture/fraude)."""

from pathlib import Path

from vericlaim.agents.pdf_analysis.document_backend import DeterministicDocumentBackend
from vericlaim.agents.pdf_analysis.interfaces import OCRBackend, PDFAnalysisBackend
from vericlaim.agents.pdf_analysis.models import PDFAnalysisConfig
from vericlaim.schemas.multimodal_contracts import PDFAnalysisOutput


class PDFAnalysisAgent:
    """Orchestre l'extraction documentaire sur devis/PDF en préservant la provenance."""

    def __init__(
        self,
        backend: PDFAnalysisBackend | None = None,
        ocr_backend: OCRBackend | None = None,
        config: PDFAnalysisConfig | None = None,
    ) -> None:
        self._config = config or PDFAnalysisConfig()
        self._backend: PDFAnalysisBackend = backend or DeterministicDocumentBackend(self._config)
        self._ocr_backend = ocr_backend

    def analyze(
        self,
        document_path: Path | str,
        *,
        source_ref: str | None = None,
    ) -> PDFAnalysisOutput:
        path = Path(document_path)
        ref = source_ref or path.name

        if not path.exists() or not path.is_file():
            return PDFAnalysisOutput(
                source_ref=ref,
                confidence=0.0,
                status="failed",
                errors=["Document file not found."],
                parser_name=self._backend.parser_name,
                parser_version=self._backend.parser_version,
            )

        ext = path.suffix.lower()
        if not self._backend.supports_extension(ext):
            return PDFAnalysisOutput(
                source_ref=ref,
                confidence=0.0,
                status="unsupported",
                errors=[f"Unsupported document extension: {ext or 'none'}"],
                parser_name=self._backend.parser_name,
                parser_version=self._backend.parser_version,
                extraction_metadata={"extension": ext},
            )

        try:
            return self._backend.analyze(path, source_ref=ref, ocr_backend=self._ocr_backend)
        except Exception as exc:  # Un parseur tiers ne doit pas faire tomber le pipeline.
            return PDFAnalysisOutput(
                source_ref=ref,
                confidence=0.0,
                status="failed",
                errors=[f"{type(exc).__name__}: {exc}"],
                parser_name=self._backend.parser_name,
                parser_version=self._backend.parser_version,
                extraction_metadata={"extension": ext},
            )
