# Gemini multimodal extraction — Phase 3

The injectable document backend is `GeminiPDFAnalysisBackend`, and raster inputs
can be routed through `GeminiImageRouter`. The PDF path uses Gemini structured
outputs validated with Pydantic and leaves `.txt` documents on the deterministic
parser. The image router returns either a `PDFAnalysisOutput` for a photographed
document or an `ImageAnalysisOutput` for visible vehicle damage; unsupported or
uncertain classifications do not create document evidence.

## Local verification

The synthetic image, native PDF, and scanned PDF fixtures are under
`tests/fixtures/`. Their Ground Truth files are independently authored and are
not part of the organizer-provided `data/` directory. Unit tests use a mocked
Gemini client; they do not consume API quota.

## Bounded live evaluation

Before any network request, verify in AI Studio that the configured project is
on the Free Tier with billing disabled. The SDK cannot verify billing status.
Then run the bounded evaluator with the local `.env`:

```bash
uv run --env-file .env python -m vericlaim.agents.pdf_analysis.evaluate_gemini_backend --confirm-free-tier
```

This makes exactly two extraction calls: one for the synthetic document image
and one for the scanned synthetic PDF. It records the actual model responses,
available token usage, backend latency, and Field Accuracy, Precision, Recall,
F1, Hallucination Rate, and Missing Field Rate. It reuses the captured PDF
response in the orchestration/decision pipeline, so no additional Gemini call
is needed to produce the evaluator-compatible decision. Existing output files
are not overwritten. The report and decision are written to
`results/gemini-phase3.json` and `results/gemini-example-decision.json`.

The two fixtures are a feasibility check, not a representative performance
sample. Gemini-reported confidence is uncalibrated; PDF scanned/native status
is model-reported and is not independently verified with OCR. Current shared
contracts do not express explicit associations between multiple drivers and
vehicles, so the extraction prompt prohibits inferring them and may report a
limitation instead. A failed extraction is retained as a failed/uncertain result
and is not converted into fabricated evidence.

## Initial live run

The confirmed run used exactly two Gemini calls. The scanned PDF was extracted
successfully: all 15 Ground Truth fields matched (Field Accuracy, Precision,
Recall, and F1 = 1.0; Hallucination Rate and Missing Field Rate = 0.0). The
backend reported 3.288 seconds and 1,752 total tokens (810 prompt, 942
completion). This is one synthetic document, not a performance claim.

The image request returned a response that failed structured-output validation,
so no document route or image evidence was accepted. Against the 15-field
Ground Truth, Field Accuracy was 0.4667, Precision/Recall/F1 were 0, Missing
Field Rate was 1.0, and Hallucination Rate was 0.0. The initial failure path
did not retain the image response's latency or token counts; these are recorded
as unavailable rather than estimated.

One separately authorized image-only retry also failed at the root structured
route validator (`value_error`, root location), leaving the same metrics. That
request took 6.055 seconds and used 2,236 tokens (1,351 prompt, 885 completion).
Its actual response and telemetry are in
`results/gemini-phase3-image-retry.json`. No PDF call was repeated. The retry
captured only the error type, not the validator's safe message; the backend now
retains that message without input values for a future, separately authorized
diagnostic call. No third call was made.

The decision generated from the successful PDF extraction is `undetermined`
with route `fraud_review` and fraud score 0.85. It records date and declared
amount contradictions against the synthetic claim; these are review signals,
not proof of fraud. The native PDF path is covered by mocked unit tests but has
not had a live Gemini call. The complete local suite passed 360 tests.
