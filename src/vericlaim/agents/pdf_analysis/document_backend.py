"""Backend déterministe d'extraction pour devis texte synthétiques et PDF natifs/scannés."""

from datetime import date
from pathlib import Path
import re
import unicodedata
import zlib

from vericlaim.agents.pdf_analysis.interfaces import OCRBackend
from vericlaim.agents.pdf_analysis.models import (
    PDFAnalysisConfig,
    PDFAnalysisOutput,
    PDFDocumentType,
    PDFExtractedField,
    PDFExtractionStatus,
    PDFPageReference,
    PDFTable,
)

_AMOUNT_RE = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)\s*(?:EUR|€)?\s*$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_TEXT_LITERAL_RE = re.compile(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj")

_REQUIRED_ESTIMATE_FIELDS = ("reference", "damaged_zone", "amount_eur", "estimate_date")


def _normalize_key(key: str) -> str:
    decomposed = unicodedata.normalize("NFKD", key)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(stripped.lower().split())


def _unescape_pdf_literal(raw: bytes) -> str:
    text = raw.decode("latin-1", errors="ignore")
    return (
        text.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", "\n")
    )


def _extract_native_pdf_text(raw: bytes) -> tuple[str, int]:
    """Extrait le texte des flux PDF natifs sans dépendance externe."""
    chunks: list[str] = []

    for match in _PDF_TEXT_LITERAL_RE.finditer(raw):
        chunks.append(_unescape_pdf_literal(match.group(1)))

    for stream_match in _PDF_STREAM_RE.finditer(raw):
        stream_data = stream_match.group(1)
        try:
            decompressed = zlib.decompress(stream_data)
        except zlib.error:
            decompressed = stream_data
        for match in _PDF_TEXT_LITERAL_RE.finditer(decompressed):
            chunks.append(_unescape_pdf_literal(match.group(1)))

    page_count = max(1, len(re.findall(rb"/Type\s*/Page\b", raw)))
    return "\n".join(line.strip() for line in chunks if line.strip()), page_count


def _extract_pipe_tables(text: str, *, page_number: int = 1) -> list[PDFTable]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pipe_lines = [line for line in lines if "|" in line and line.count("|") >= 1]
    if len(pipe_lines) < 2:
        return []
    parsed_rows = [[cell.strip() for cell in line.split("|") if cell.strip()] for line in pipe_lines]
    parsed_rows = [row for row in parsed_rows if row]
    if len(parsed_rows) < 2:
        return []
    return [
        PDFTable(
            page_number=page_number,
            headers=parsed_rows[0],
            rows=parsed_rows[1:],
        )
    ]


class DeterministicDocumentBackend:
    """Parseur documentaire déterministe pour `.txt` synthétiques et `.pdf` natifs/scannés."""

    parser_name: str = "vericlaim-deterministic-document-parser"
    parser_version: str = "1.0.0"

    def __init__(self, config: PDFAnalysisConfig | None = None) -> None:
        self._config = config or PDFAnalysisConfig()

    def supports_extension(self, extension: str) -> bool:
        return extension.lower() in {".pdf", ".txt"}

    def analyze(
        self,
        document_path: Path,
        *,
        source_ref: str,
        ocr_backend: OCRBackend | None = None,
    ) -> PDFAnalysisOutput:
        ext = document_path.suffix.lower()
        try:
            raw = document_path.read_bytes()
        except OSError as exc:
            return PDFAnalysisOutput(
                source_ref=source_ref,
                confidence=0.0,
                status="failed",
                errors=[f"Document illisible : {exc}"],
                parser_name=self.parser_name,
                parser_version=self.parser_version,
            )

        if not raw.strip():
            return PDFAnalysisOutput(
                source_ref=source_ref,
                confidence=0.0,
                status="empty",
                errors=["Document vide."],
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                extraction_metadata={"document_format": "pdf" if ext == ".pdf" else "text"},
            )

        if ext == ".txt":
            if b"\x00" in raw:
                return PDFAnalysisOutput(
                    source_ref=source_ref,
                    confidence=0.0,
                    status="failed",
                    errors=["Le document texte contient des octets binaires nuls."],
                    parser_name=self.parser_name,
                    parser_version=self.parser_version,
                )
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                return PDFAnalysisOutput(
                    source_ref=source_ref,
                    confidence=0.0,
                    status="failed",
                    errors=[f"Encodage UTF-8 invalide : {exc}"],
                    parser_name=self.parser_name,
                    parser_version=self.parser_version,
                )
            return self._parse_structured_text(
                text=text,
                source_ref=source_ref,
                doc_format="text",
                page_references=[PDFPageReference(page_number=1, section="full_text", source_ref=f"{source_ref}#page=1")],
                base_confidence=0.99,
                is_scanned=False,
                ocr_applied=False,
            )

        if ext == ".pdf":
            return self._analyze_pdf_bytes(raw, document_path, source_ref=source_ref, ocr_backend=ocr_backend)

        return PDFAnalysisOutput(
            source_ref=source_ref,
            confidence=0.0,
            status="unsupported",
            errors=[f"Extension documentaire non supportée : {ext or 'aucune'}"],
            parser_name=self.parser_name,
            parser_version=self.parser_version,
        )

    def _analyze_pdf_bytes(
        self,
        raw: bytes,
        pdf_path: Path,
        *,
        source_ref: str,
        ocr_backend: OCRBackend | None,
    ) -> PDFAnalysisOutput:
        if not raw.startswith(b"%PDF-"):
            return PDFAnalysisOutput(
                source_ref=source_ref,
                confidence=0.0,
                status="failed",
                errors=["PDF invalide : en-tête %PDF- absent."],
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                extraction_metadata={"document_format": "pdf"},
            )
        if b"%%EOF" not in raw and b"endobj" not in raw:
            return PDFAnalysisOutput(
                source_ref=source_ref,
                confidence=0.0,
                status="failed",
                errors=["PDF malformé ou tronqué : marqueur EOF/endobj absent."],
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                extraction_metadata={"document_format": "pdf"},
            )

        native_text, page_count = _extract_native_pdf_text(raw)
        alnum_chars = sum(1 for ch in native_text if ch.isalnum())

        if alnum_chars < self._config.min_text_chars_for_native_pdf:
            if ocr_backend is not None and self._config.enable_ocr_fallback:
                try:
                    ocr_text, ocr_pages, ocr_conf = ocr_backend.extract_text(pdf_path)
                except Exception as exc:
                    return PDFAnalysisOutput(
                        source_ref=source_ref,
                        is_scanned=True,
                        ocr_applied=True,
                        confidence=0.0,
                        status="failed",
                        errors=[f"Échec OCR ({type(exc).__name__}) : {exc}"],
                        parser_name=f"{self.parser_name}+{ocr_backend.ocr_name}",
                        parser_version=ocr_backend.ocr_version,
                        extraction_metadata={"document_format": "pdf", "page_count": page_count},
                    )
                if not ocr_text.strip():
                    return PDFAnalysisOutput(
                        source_ref=source_ref,
                        is_scanned=True,
                        ocr_applied=True,
                        confidence=0.0,
                        status="empty",
                        page_references=ocr_pages,
                        warnings=["Aucun texte détecté même après OCR."],
                        parser_name=f"{self.parser_name}+{ocr_backend.ocr_name}",
                        parser_version=ocr_backend.ocr_version,
                        extraction_metadata={"document_format": "pdf", "page_count": page_count},
                    )
                return self._parse_structured_text(
                    text=ocr_text,
                    source_ref=source_ref,
                    doc_format="pdf",
                    page_references=ocr_pages or [
                        PDFPageReference(page_number=1, section="ocr", source_ref=f"{source_ref}#page=1")
                    ],
                    base_confidence=ocr_conf,
                    is_scanned=True,
                    ocr_applied=True,
                    parser_override=(f"{self.parser_name}+{ocr_backend.ocr_name}", ocr_backend.ocr_version),
                )

            return PDFAnalysisOutput(
                source_ref=source_ref,
                document_type="unknown",
                page_references=[
                    PDFPageReference(page_number=p, source_ref=f"{source_ref}#page={p}")
                    for p in range(1, page_count + 1)
                ],
                is_scanned=True,
                ocr_applied=False,
                confidence=0.0,
                status="scanned_ocr_required",
                warnings=["Document PDF scanné sans texte natif : OCR requis pour extraire les champs."],
                parser_name=self.parser_name,
                parser_version=self.parser_version,
                extraction_metadata={"document_format": "pdf", "page_count": page_count},
            )

        pages = [
            PDFPageReference(page_number=p, source_ref=f"{source_ref}#page={p}")
            for p in range(1, page_count + 1)
        ]
        return self._parse_structured_text(
            text=native_text,
            source_ref=source_ref,
            doc_format="pdf",
            page_references=pages,
            base_confidence=0.95,
            is_scanned=False,
            ocr_applied=False,
        )

    def _parse_structured_text(
        self,
        *,
        text: str,
        source_ref: str,
        doc_format: str,
        page_references: list[PDFPageReference],
        base_confidence: float,
        is_scanned: bool,
        ocr_applied: bool,
        parser_override: tuple[str, str] | None = None,
    ) -> PDFAnalysisOutput:
        raw_pairs: dict[str, tuple[str, str]] = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            raw_key, _, val = line.partition(":")
            norm_k = _normalize_key(raw_key)
            if norm_k and val.strip():
                raw_pairs.setdefault(norm_k, (raw_key.strip(), val.strip()))

        extracted: list[PDFExtractedField] = []
        warnings: list[str] = []
        errors: list[str] = []
        missing_fields: list[str] = []

        if "reference" in raw_pairs:
            raw_k, val = raw_pairs["reference"]
            extracted.append(
                PDFExtractedField(
                    field_name="reference",
                    value=val,
                    confidence=base_confidence,
                    page_number=1,
                    source_ref=f"{source_ref}#{raw_k}",
                    raw_text=val,
                )
            )
        else:
            missing_fields.append("reference")

        if "vehicule" in raw_pairs:
            raw_k, val = raw_pairs["vehicule"]
            extracted.append(
                PDFExtractedField(
                    field_name="vehicle_model",
                    value=val,
                    confidence=base_confidence,
                    page_number=1,
                    source_ref=f"{source_ref}#{raw_k}",
                    raw_text=val,
                )
            )

        if "zone" in raw_pairs:
            raw_k, val = raw_pairs["zone"]
            extracted.append(
                PDFExtractedField(
                    field_name="damaged_zone",
                    value=val,
                    confidence=base_confidence,
                    page_number=1,
                    source_ref=f"{source_ref}#{raw_k}",
                    raw_text=val,
                )
            )
        else:
            missing_fields.append("damaged_zone")

        amount_key = next(
            (k for k in ("montant total ttc", "montant ttc", "montant") if k in raw_pairs),
            None,
        )
        if amount_key is not None:
            raw_k, val = raw_pairs[amount_key]
            match = _AMOUNT_RE.match(val)
            if not match:
                errors.append(f"Montant malformé ({val!r}).")
            else:
                amount = float(match.group(1).replace(",", "."))
                if amount <= 0:
                    errors.append("Le montant du devis doit être strictement positif.")
                else:
                    extracted.append(
                        PDFExtractedField(
                            field_name="amount_eur",
                            value=amount,
                            confidence=base_confidence,
                            page_number=1,
                            source_ref=f"{source_ref}#{raw_k}",
                            raw_text=val,
                        )
                    )
        else:
            missing_fields.append("amount_eur")

        if "date du devis" in raw_pairs:
            raw_k, val = raw_pairs["date du devis"]
            if not _ISO_DATE_RE.match(val):
                errors.append(f"Date de devis non ISO YYYY-MM-DD ({val!r}).")
            else:
                try:
                    est_d = date.fromisoformat(val)
                    extracted.append(
                        PDFExtractedField(
                            field_name="estimate_date",
                            value=est_d.isoformat(),
                            confidence=base_confidence,
                            page_number=1,
                            source_ref=f"{source_ref}#{raw_k}",
                            raw_text=val,
                        )
                    )
                except ValueError:
                    errors.append(f"Date calendaire invalide ({val!r}).")
        else:
            missing_fields.append("estimate_date")

        for extra_k, norm_name in (
            ("police", "policy_id"),
            ("policy id", "policy_id"),
            ("description", "repair_description"),
        ):
            if extra_k in raw_pairs:
                raw_k, val = raw_pairs[extra_k]
                extracted.append(
                    PDFExtractedField(
                        field_name=norm_name,
                        value=val,
                        confidence=base_confidence,
                        page_number=1,
                        source_ref=f"{source_ref}#{raw_k}",
                        raw_text=val,
                    )
                )

        tables = _extract_pipe_tables(text, page_number=1)
        doc_type: PDFDocumentType = (
            "repair_estimate"
            if any(f.field_name in _REQUIRED_ESTIMATE_FIELDS for f in extracted)
            else "unknown"
        )

        parser_name, parser_version = parser_override or (self.parser_name, self.parser_version)

        if errors and not extracted:
            return PDFAnalysisOutput(
                source_ref=source_ref,
                document_type=doc_type,
                extracted_fields=[],
                missing_fields=missing_fields,
                tables=tables,
                page_references=page_references,
                is_scanned=is_scanned,
                ocr_applied=ocr_applied,
                confidence=0.0,
                status="failed",
                warnings=warnings,
                errors=errors,
                parser_name=parser_name,
                parser_version=parser_version,
                extraction_metadata={"document_format": doc_format},
            )

        if not extracted:
            return PDFAnalysisOutput(
                source_ref=source_ref,
                document_type="unknown",
                extracted_fields=[],
                missing_fields=missing_fields,
                tables=tables,
                page_references=page_references,
                is_scanned=is_scanned,
                ocr_applied=ocr_applied,
                confidence=0.0,
                status="failed",
                warnings=warnings,
                errors=["Aucun champ structuré exploitable n'a pu être extrait du document."],
                parser_name=parser_name,
                parser_version=parser_version,
                extraction_metadata={"document_format": doc_format},
            )

        status: PDFExtractionStatus
        if missing_fields or errors:
            status = "partial"
            warnings.append(f"Champs manquants ou non valides : {', '.join(missing_fields or errors)}.")
        elif ocr_applied:
            status = "ocr_extracted"
        else:
            status = "extracted"

        return PDFAnalysisOutput(
            source_ref=source_ref,
            document_type=doc_type,
            extracted_fields=extracted,
            missing_fields=missing_fields,
            tables=tables,
            page_references=page_references,
            is_scanned=is_scanned,
            ocr_applied=ocr_applied,
            confidence=base_confidence,
            status=status,
            warnings=warnings,
            errors=errors,
            parser_name=parser_name,
            parser_version=parser_version,
            extraction_metadata={"document_format": doc_format},
        )
