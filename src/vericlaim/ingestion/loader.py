"""Deterministic loaders normalizing both official claim formats."""

import json
import math
import re
from datetime import date, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from pydantic import ValidationError

from vericlaim.schemas.claim import (
    AttachmentRef,
    AttachmentType,
    IncidentInfo,
    IngestionError,
    NormalizedClaim,
    PolicyInfo,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_IMAGE_EXT = {".svg", ".png", ".jpg", ".jpeg", ".webp"}
_DOC_EXT = {".pdf", ".txt"}
_AUDIO_EXT = {".wav", ".mp3", ".m4a"}


def _invalid(message: str, source_ref: str | None = None) -> IngestionError:
    return IngestionError("invalid_input", message, source_ref=source_ref)


def _read_json_file(path: Path) -> Any:
    if not path.exists() or not path.is_file():
        raise _invalid("File not found.", path.name)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise _invalid(f"File could not be read: {exc}", path.name) from exc
    except json.JSONDecodeError as exc:
        raise _invalid(f"Malformed JSON: {exc}", path.name) from exc


def _require_dict(value: Any, name: str, source_ref: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _invalid(f"'{name}' must be a JSON object.", source_ref)
    return value


def _require_str(obj: dict[str, Any], key: str, source_ref: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"Missing or invalid string field '{key}'.", source_ref)
    return value.strip()


def _optional_str(obj: dict[str, Any], key: str, source_ref: str) -> str | None:
    if key not in obj or obj[key] is None:
        return None
    value = obj[key]
    if not isinstance(value, str):
        raise _invalid(f"Field '{key}' must be a string.", source_ref)
    return value


def _parse_iso_date(value: Any, field_name: str, source_ref: str) -> date:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        raise _invalid(f"Field '{field_name}' must be an ISO date (YYYY-MM-DD).", source_ref)
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise _invalid(f"Field '{field_name}' is not a valid calendar date: {value}", source_ref) from exc


def _parse_iso_datetime(value: Any, field_name: str, source_ref: str) -> datetime:
    if not isinstance(value, str):
        raise _invalid(f"Field '{field_name}' must be an ISO datetime string.", source_ref)
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise _invalid(f"Field '{field_name}' is not a valid ISO datetime: {value}", source_ref) from exc


def _parse_amount(value: Any, field_name: str, source_ref: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _invalid(f"Field '{field_name}' must be a JSON number.", source_ref)
    if not math.isfinite(value) or value < 0:
        raise _invalid(f"Field '{field_name}' must be a finite, non-negative number.", source_ref)
    return float(value)


def _infer_attachment_type(path_str: str, declared: str | None = None) -> AttachmentType:
    suffix = Path(path_str).suffix.lower()
    if suffix in _IMAGE_EXT:
        return "image"
    if suffix in _DOC_EXT:
        return "pdf"
    if suffix in _AUDIO_EXT:
        return "audio"
    if declared in ("image", "pdf", "audio", "document"):
        return declared  # type: ignore[return-value]
    return "unknown"


def _resolve_attachment_path(base_dir: Path, raw_path: Any, allowed_root: Path) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _invalid("Attachment path must be a non-empty string.")
    candidate = raw_path.strip()
    windows_path = PureWindowsPath(candidate)
    # Les déclarations peuvent être produites sous Windows mais sont aussi
    # traitées sous Linux. Rejeter explicitement les chemins absolus/lecteurs
    # Windows évite qu'ils deviennent de simples noms de fichiers inoffensifs
    # sur Linux puis soient acceptés dans un déploiement Windows.
    if Path(candidate).is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise _invalid("Attachment path must be relative to the allowed root.", raw_path)

    resolved = (base_dir / candidate).resolve()
    if not resolved.is_relative_to(allowed_root.resolve()):
        raise _invalid("Attachment path escapes the allowed root.", raw_path)
    return resolved


def _build_attachment(
    raw_path: Any, declared: str | None, base_dir: Path, allowed_root: Path
) -> AttachmentRef:
    resolved = _resolve_attachment_path(base_dir, raw_path, allowed_root)
    return AttachmentRef(
        attachment_type=_infer_attachment_type(raw_path, declared),
        original_path=raw_path.strip(),
        resolved_path=resolved,
        exists=resolved.is_file(),
        filename=resolved.name,
    )


def _enforce_strict(attachments: list[AttachmentRef], strict: bool, source_ref: str) -> None:
    if strict:
        missing = [a.original_path for a in attachments if not a.exists]
        if missing:
            raise _invalid(f"Referenced attachments not found: {missing}", source_ref)


def _validate(model_factory, source_ref: str):
    try:
        return model_factory()
    except ValidationError as exc:
        raise _invalid(f"Schema validation failed: {exc}", source_ref) from exc


def _parse_policy(
    raw: Any, *, source_ref: str, coverages: list[str], policy_source_ref: str
) -> PolicyInfo:
    obj = _require_dict(raw, "policy", source_ref)
    return _validate(
        lambda: PolicyInfo(
            policy_id=_require_str(obj, "policy_id", source_ref),
            product=_optional_str(obj, "product", source_ref),
            effective_from=(
                _parse_iso_date(obj["effective_from"], "effective_from", source_ref)
                if obj.get("effective_from") is not None
                else None
            ),
            effective_to=(
                _parse_iso_date(obj["effective_to"], "effective_to", source_ref)
                if obj.get("effective_to") is not None
                else None
            ),
            coverages=coverages,
            deductible_eur=_parse_amount(obj.get("deductible_eur"), "deductible_eur", source_ref),
            source_ref=policy_source_ref,
        ),
        source_ref,
    )


def load_sample_claim(
    claim_path: Path | str,
    *,
    allowed_root: Path | None = None,
    strict_attachments: bool = False,
) -> NormalizedClaim:
    path = Path(claim_path)
    ref = path.name
    root = (allowed_root or path.resolve().parent).resolve()
    data = _require_dict(_read_json_file(path), "claim", ref)

    incident = _require_dict(data.get("incident"), "incident", ref)
    policy = _require_dict(data.get("policy"), "policy", ref)

    domain = data.get("domain", "auto")
    if domain != "auto":
        raise _invalid(f"Unsupported domain: {domain!r}.", ref)

    coverage = policy.get("coverage")
    if isinstance(coverage, str):
        coverages = [coverage]
    elif isinstance(coverage, list) and all(isinstance(c, str) for c in coverage):
        coverages = list(coverage)
    else:
        raise _invalid("Field 'policy.coverage' must be a string or list of strings.", ref)

    raw_attachments = data.get("attachments", [])
    if not isinstance(raw_attachments, list):
        raise _invalid("Field 'attachments' must be a list.", ref)
    attachments: list[AttachmentRef] = []
    for item in raw_attachments:
        item = _require_dict(item, "attachments[]", ref)
        declared = item.get("type")
        attachments.append(
            _build_attachment(item.get("path"), declared if isinstance(declared, str) else None, path.parent, root)
        )
    _enforce_strict(attachments, strict_attachments, ref)

    declared_at = data.get("declared_at")
    policy_info = _parse_policy(
        {**policy, "policy_id": policy.get("policy_id")},
        source_ref=ref,
        coverages=coverages,
        policy_source_ref=f"{ref}#/policy",
    )

    return _validate(
        lambda: NormalizedClaim(
            claim_id=_require_str(data, "claim_id", ref),
            domain="auto",
            declared_at=(
                _parse_iso_datetime(declared_at, "declared_at", ref) if declared_at is not None else None
            ),
            incident=IncidentInfo(
                incident_date=_parse_iso_date(incident.get("date"), "incident.date", ref),
                incident_type=_optional_str(incident, "type", ref),
                location=_optional_str(incident, "location", ref),
                description=_require_str(incident, "description", ref),
            ),
            declared_amount_eur=_parse_amount(
                incident.get("estimated_amount_eur"), "incident.estimated_amount_eur", ref
            ),
            declared_amount_source_ref=f"{ref}#/incident/estimated_amount_eur",
            source_format="sample_claim",
            source_file=ref,
            policy=policy_info,
            attachments=attachments,
        ),
        ref,
    )


def load_policies(policies_path: Path | str) -> dict[str, PolicyInfo]:
    path = Path(policies_path)
    ref = path.name
    data = _read_json_file(path)
    if not isinstance(data, list):
        raise _invalid("Policies file must contain a JSON list.", ref)

    policies: dict[str, PolicyInfo] = {}
    for raw in data:
        obj = _require_dict(raw, "policy", ref)
        policy_id = _require_str(obj, "policy_id", ref)
        if policy_id in policies:
            raise _invalid(f"Duplicate policy_id: {policy_id}", ref)
        coverage = obj.get("coverage")
        if not isinstance(coverage, list) or not all(isinstance(c, str) for c in coverage):
            raise _invalid(f"Policy {policy_id}: 'coverage' must be a list of strings.", ref)
        policies[policy_id] = _parse_policy(
            obj, source_ref=ref, coverages=list(coverage), policy_source_ref=f"{ref}#{policy_id}"
        )
    return policies


def load_synthetic_claims(
    claims_path: Path | str,
    policies_path: Path | str,
    *,
    allowed_root: Path | None = None,
    strict_attachments: bool = False,
) -> list[NormalizedClaim]:
    path = Path(claims_path)
    ref = path.name
    root = (allowed_root or path.resolve().parent.parent).resolve()
    policies = load_policies(policies_path)

    data = _read_json_file(path)
    if not isinstance(data, list):
        raise _invalid("Claims file must contain a JSON list.", ref)

    claims: list[NormalizedClaim] = []
    seen: set[str] = set()
    for raw in data:
        obj = _require_dict(raw, "claim", ref)
        claim_id = _require_str(obj, "claim_id", ref)
        if claim_id in seen:
            raise _invalid(f"Duplicate claim_id: {claim_id}", ref)
        seen.add(claim_id)
        claim_ref = f"{ref}#{claim_id}"

        policy_id = _require_str(obj, "policy_id", claim_ref)
        policy = policies.get(policy_id)
        if policy is None:
            raise _invalid(f"Unknown policy_id: {policy_id}", claim_ref)

        incident = _require_dict(obj.get("incident"), "incident", claim_ref)

        raw_attachments = obj.get("attachments", [])
        if not isinstance(raw_attachments, list):
            raise _invalid("Field 'attachments' must be a list.", claim_ref)
        attachments = [_build_attachment(a, None, path.parent, root) for a in raw_attachments]
        _enforce_strict(attachments, strict_attachments, claim_ref)

        claims.append(
            _validate(
                lambda obj=obj, incident=incident, policy=policy, attachments=attachments, claim_id=claim_id, claim_ref=claim_ref: NormalizedClaim(
                    claim_id=claim_id,
                    domain="auto",
                    reported_by=_optional_str(obj, "reported_by", claim_ref),
                    incident=IncidentInfo(
                        incident_date=_parse_iso_date(incident.get("date"), "incident.date", claim_ref),
                        incident_type=_optional_str(incident, "type", claim_ref),
                        location=_optional_str(incident, "location", claim_ref),
                        description=_require_str(incident, "description", claim_ref),
                    ),
                    declared_amount_eur=_parse_amount(
                        obj.get("estimated_amount_eur"), "estimated_amount_eur", claim_ref
                    ),
                    declared_amount_source_ref=f"{ref}#{claim_id}/estimated_amount_eur",
                    source_format="synthetic_dataset",
                    source_file=ref,
                    policy=policy,
                    attachments=attachments,
                ),
                claim_ref,
            )
        )
    return claims


def load_synthetic_claim(
    claim_id: str,
    claims_path: Path | str,
    policies_path: Path | str,
    *,
    allowed_root: Path | None = None,
    strict_attachments: bool = False,
) -> NormalizedClaim:
    for claim in load_synthetic_claims(
        claims_path,
        policies_path,
        allowed_root=allowed_root,
        strict_attachments=strict_attachments,
    ):
        if claim.claim_id == claim_id:
            return claim
    raise _invalid(f"Claim not found: {claim_id}", Path(claims_path).name)
