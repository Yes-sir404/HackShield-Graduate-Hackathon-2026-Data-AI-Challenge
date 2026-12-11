"""Une image synthétique ; résultats bruts conservés avec provenance."""

import argparse
import json
from pathlib import Path

from .gemini_client import GeminiClient, GeminiConfig
from .image_document import ImageDocumentExtractor


def compare(expected: dict, predicted: dict) -> dict:
    rows = []
    tp = fp = fn = missing = hallucinated = correct = 0
    for name in sorted(set(expected) | set(predicted)):
        truth, value = expected.get(name), predicted.get(name)
        match = type(truth) is type(value) and truth == value
        if isinstance(truth, (float, int)) and not isinstance(truth, bool):
            match = isinstance(value, (float, int)) and not isinstance(value, bool) and truth == value
        correct += match
        if truth is None and value is None:
            state = "correct_absence"
        elif truth is None:
            state = "hallucinated"; fp += 1; hallucinated += 1
        elif value is None:
            state = "missing"; fn += 1; missing += 1
        elif match:
            state = "correct"; tp += 1
        else:
            state = "wrong_value"; fp += 1; fn += 1
        rows.append(dict(field=name, expected=truth, predicted=value, status=state))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    positives = sum(v is not None for v in expected.values())
    predictions = sum(v is not None for v in predicted.values())
    return dict(field_accuracy=correct / len(rows) if rows else 0.0,
        precision=precision, recall=recall,
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0,
        missing_field_rate=missing/positives if positives else 0.0,
        hallucination_rate=hallucinated/predictions if predictions else 0.0,
        comparison=rows)


def main():
    parser = argparse.ArgumentParser(description="Test de faisabilité sur notre seule fixture synthétique.")
    parser.add_argument("--confirm-free-tier", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/gemini-phase3.json"))
    args = parser.parse_args()
    if not args.confirm_free_tier:
        parser.error("Vérifier le Free Tier puis ajouter --confirm-free-tier.")
    root = Path(__file__).resolve().parents[4]
    fixture = root / "tests/fixtures/repair-estimate.png"
    truth = json.loads(fixture.with_name("repair-estimate.ground-truth.json").read_text())["fields"]
    with GeminiClient(GeminiConfig.from_env()) as client:
        result = ImageDocumentExtractor(client).analyze(fixture, source_ref=fixture.name)
    if result.status in {"failed", "unsupported"}:
        print(result.model_dump_json(indent=2))
        return 1
    predicted = {field.field_name: field.value for field in result.extracted_fields}
    report = dict(scope="One synthetic image; feasibility only, not representative performance.",
        extraction=result.model_dump(), evaluation=compare(truth, predicted))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
