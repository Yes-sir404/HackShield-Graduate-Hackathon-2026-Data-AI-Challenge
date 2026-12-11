"""Single-call diagnostic evaluation of the synthetic document image route."""

import argparse
import json
from pathlib import Path
from typing import Any

from vericlaim.agents.pdf_analysis.evaluate_image import compare
from vericlaim.agents.pdf_analysis.gemini_backend import GeminiImageRouter
from vericlaim.agents.pdf_analysis.gemini_client import GeminiClient, GeminiConfig


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retry exactly one synthetic document-image extraction."
    )
    parser.add_argument(
        "--confirm-free-tier",
        action="store_true",
        help="Confirm that the configured AI Studio project is Free Tier without billing enabled.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/gemini-phase3-image-retry.json"),
    )
    args = parser.parse_args()
    if not args.confirm_free_tier:
        parser.error("Verify the AI Studio Free Tier and pass --confirm-free-tier before network calls.")

    repo_root = Path(__file__).resolve().parents[4]
    output_path = args.output if args.output.is_absolute() else repo_root / args.output
    if output_path.exists():
        parser.error("Refusing to overwrite an existing image-retry result.")

    fixture_dir = repo_root / "tests/fixtures"
    image_path = fixture_dir / "repair-estimate.png"
    truth_path = fixture_dir / "repair-estimate.ground-truth.json"
    ground_truth = json.loads(truth_path.read_text(encoding="utf-8"))["fields"]

    with GeminiClient(GeminiConfig.from_env()) as client:
        result = GeminiImageRouter(client).analyze(
            image_path,
            source_ref=image_path.name,
        )

    document_output = result.document_output
    if document_output is not None:
        predicted = {
            field.field_name: field.value
            for field in document_output.extracted_fields
        }
        extraction: dict[str, Any] = document_output.model_dump(mode="json")
    elif result.image_output is not None:
        predicted = {}
        extraction = result.image_output.model_dump(mode="json")
    else:
        raise RuntimeError("Image router returned neither a document nor an image result.")

    report = {
        "scope": "One additional call on the same synthetic image; feasibility only.",
        "api_calls": 1,
        "model": client.model,
        "source": "tests/fixtures/repair-estimate.png",
        "document_route_selected": document_output is not None,
        "extraction": extraction,
        "evaluation": compare(ground_truth, predicted),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output_file:
        output_file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if document_output is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
