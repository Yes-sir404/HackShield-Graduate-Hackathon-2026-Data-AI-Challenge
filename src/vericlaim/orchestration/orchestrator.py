"""Orchestrateur multi-agent et multimodal (propriété Yassir)."""

import time
from pathlib import Path
from typing import Any

from vericlaim.adapters import EvidenceAdapter
from vericlaim.agents.generator import GeneratorAgent
from vericlaim.agents.image_analysis import ImageAnalysisAgent
from vericlaim.agents.pdf_analysis import PDFAnalysisAgent
from vericlaim.agents.pdf_analysis.gemini_backend import GeminiImageRouter
from vericlaim.agents.reflection import ReflectionAgent
from vericlaim.analysis.relevance import classify_evidence_relevance
from vericlaim.analysis.tools import EvidenceToolRegistry
from vericlaim.decision import evaluate_decision, parse_contract_clauses
from vericlaim.decision.models import ContractClause, DecisionResult
from vericlaim.ingestion import build_claim_evidences, build_evidence_store
from vericlaim.orchestration.models import OrchestratedDecision
from vericlaim.schemas.agent_contracts import (
    AgentExecutionContext,
    FinalAnalysisResult,
    GeneratorInput,
    GeneratorOutput,
    ReflectionInput,
    ReflectionOutput,
)
from vericlaim.schemas.analysis import AgentExecutionMetrics
from vericlaim.schemas.claim import IngestionError, NormalizedClaim
from vericlaim.schemas.evidence import ConsistencyReport, EvidenceStore, FraudAssessment
from vericlaim.validation import EvidenceValidator


def _sum_optional_ints(a: int | None, b: int | None) -> int | None:
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


class AgentOrchestrator:
    """Coordonne ingestion multimodale -> Adapter -> outils 1x -> Generator -> Reflection -> Validator."""

    def __init__(
        self,
        generator: GeneratorAgent | None = None,
        reflection: ReflectionAgent | None = None,
        validator: EvidenceValidator | None = None,
        *,
        image_agent: ImageAnalysisAgent | None = None,
        pdf_agent: PDFAnalysisAgent | None = None,
        document_image_router: GeminiImageRouter | None = None,
        evidence_adapter: EvidenceAdapter | None = None,
        max_tool_workers: int = 4,
        precompute_independent_tools: bool = True,
    ) -> None:
        if max_tool_workers < 1:
            raise ValueError("max_tool_workers doit être >= 1.")
        self._generator = generator or GeneratorAgent()
        self._reflection = reflection or ReflectionAgent()
        self._validator = validator or EvidenceValidator()
        self._image_agent = image_agent or ImageAnalysisAgent()
        self._pdf_agent = pdf_agent or PDFAnalysisAgent()
        self._document_image_router = document_image_router
        self._evidence_adapter = evidence_adapter or EvidenceAdapter()
        self._max_tool_workers = max_tool_workers
        self._precompute_independent_tools = precompute_independent_tools

    def run_from_claim(
        self,
        claim: NormalizedClaim,
        *,
        task_instructions: str = "",
    ) -> FinalAnalysisResult:
        """Construit l'EvidenceStore depuis un NormalizedClaim puis exécute le pipeline."""
        store = build_evidence_store(claim)
        return self.run(claim, store, task_instructions=task_instructions)

    def run_decision(
        self,
        claim: NormalizedClaim,
        store: EvidenceStore,
        clauses: dict[str, ContractClause],
        *,
        task_instructions: str = "",
    ) -> OrchestratedDecision:
        """Run validation first, then decide from the validated store and supplied clauses."""
        analysis = self.run(claim, store, task_instructions=task_instructions)
        return self._decide_from_analysis(analysis, clauses)

    def run_decision_from_claim(
        self,
        claim: NormalizedClaim,
        *,
        contract_path: Path | str,
        task_instructions: str = "",
    ) -> OrchestratedDecision:
        """Run the deterministic ingestion and decision path for a normalized claim."""
        store = build_evidence_store(claim)
        clauses = parse_contract_clauses(contract_path)
        return self.run_decision(
            claim,
            store,
            clauses,
            task_instructions=task_instructions,
        )

    def run_multimodal_decision_from_claim(
        self,
        claim: NormalizedClaim,
        *,
        contract_path: Path | str,
        task_instructions: str = "",
    ) -> OrchestratedDecision:
        """Run injected modality agents and decide from their adapted EvidenceStore."""
        clauses = parse_contract_clauses(contract_path)
        analysis = self.run_multimodal_from_claim(
            claim,
            task_instructions=task_instructions,
        )
        return self._decide_from_analysis(analysis, clauses)

    @staticmethod
    def _decide_from_analysis(
        analysis: FinalAnalysisResult,
        clauses: dict[str, ContractClause],
    ) -> OrchestratedDecision:
        if not analysis.validation_passed:
            raise IngestionError(
                "needs_human_review",
                "Decision withheld because the analysis did not pass validation.",
                source_ref=analysis.claim_id,
            )

        store = analysis.analysis.evidence_store
        decision: DecisionResult = evaluate_decision(store, clauses)
        known_evidence_ids = {evidence.evidence_id for evidence in store.evidences}
        invalid_evidence_ids = set(decision.evidence_citations) - known_evidence_ids
        invalid_clause_ids = set(decision.clause_citations) - set(clauses)
        if invalid_evidence_ids or invalid_clause_ids:
            raise IngestionError(
                "citation_invalid",
                "Decision contains citations absent from the validated evidence or contract.",
                source_ref=analysis.claim_id,
                details={
                    "evidence_ids": sorted(invalid_evidence_ids),
                    "clause_ids": sorted(invalid_clause_ids),
                },
            )
        return OrchestratedDecision(analysis=analysis, decision=decision)

    def run_multimodal_from_claim(
        self,
        claim: NormalizedClaim,
        *,
        task_instructions: str = "",
    ) -> FinalAnalysisResult:
        """Exécute le pipeline complet : agents multimodaux -> EvidenceAdapter -> raisonnement -> validation."""
        if not isinstance(claim, NormalizedClaim):
            raise IngestionError("invalid_input", "Un NormalizedClaim valide est requis.")

        base_issues: list[str] = []
        has_routable_document_image = any(
            self._document_image_router is not None
            and self._document_image_router.supports_extension(att.resolved_path.suffix)
            for att in claim.image_attachments
        )
        base_store = EvidenceStore(
            claim_id=claim.claim_id,
            domain=claim.domain,
            evidences=build_claim_evidences(claim),
            fraud=FraudAssessment(score=0.0, signals=[]),
            consistency=ConsistencyReport(status="consistent", issues=[]),
        )

        # Classification et exécution indépendante des modalités PDF/Document et Image
        pdf_outputs = []
        estimate_attachments = claim.repair_estimate_attachments
        if not estimate_attachments and not has_routable_document_image:
            base_issues.append("No repair estimate attachment provided.")
        else:
            for att in estimate_attachments:
                pdf_outputs.append(
                    self._pdf_agent.analyze(att.resolved_path, source_ref=att.filename)
                )

        image_outputs = []
        for att in claim.image_attachments:
            if (
                self._document_image_router is not None
                and self._document_image_router.supports_extension(att.resolved_path.suffix)
            ):
                routed = self._document_image_router.analyze(
                    att.resolved_path,
                    source_ref=att.filename,
                )
                if routed.document_output is not None:
                    pdf_outputs.append(routed.document_output)
                if routed.image_output is not None:
                    image_outputs.append(routed.image_output)
            else:
                image_outputs.append(
                    self._image_agent.analyze(att.resolved_path, source_ref=att.filename)
                )

        for att in claim.missing_attachments:
            if att.attachment_type != "pdf":
                base_issues.append(f"Missing referenced attachment: {att.original_path}")

        if base_issues:
            base_store = base_store.model_copy(
                update={
                    "consistency": ConsistencyReport(
                        status="ambiguous",
                        issues=base_issues,
                    )
                }
            )

        enriched_store = self._evidence_adapter.merge_into_store(
            base_store,
            image_outputs=image_outputs,
            pdf_outputs=pdf_outputs,
        )
        return self.run(claim, enriched_store, task_instructions=task_instructions)

    def run(
        self,
        claim: NormalizedClaim,
        store: EvidenceStore,
        *,
        task_instructions: str = "",
    ) -> FinalAnalysisResult:
        if not isinstance(claim, NormalizedClaim):
            raise IngestionError("invalid_input", "Un NormalizedClaim valide est requis.")
        if not isinstance(store, EvidenceStore):
            raise IngestionError("invalid_input", "Un EvidenceStore valide est requis.")
        if claim.claim_id != store.claim_id:
            raise IngestionError(
                "invalid_input",
                f"Incohérence d'identifiant : claim={claim.claim_id} vs store={store.claim_id}.",
                source_ref=store.claim_id,
            )

        t_start = time.perf_counter()
        claim_copy = claim.model_copy(deep=True)
        store_copy = store.model_copy(deep=True)

        # Exécuter les outils Python applicables une seule fois
        registry = EvidenceToolRegistry(claim_copy, store_copy)
        applicable_tools = registry.applicable_tool_schemas()
        applicable_names = {t["function"]["name"] for t in applicable_tools}
        tool_batch = self._plan_tool_batch(claim_copy, store_copy, applicable_names)

        tool_results: dict[str, dict[str, Any]] = {}
        if tool_batch:
            batch_out = registry.execute_batch(tool_batch, max_workers=self._max_tool_workers)
            tool_results = {name: res for (name, _), res in zip(tool_batch, batch_out)}
        tool_calls_used = [call["tool"] for call in registry.calls]

        context = AgentExecutionContext(
            claim_id=claim_copy.claim_id,
            claim=claim_copy,
            evidence_store=store_copy,
            tool_results=tool_results,
            tool_calls_used=tool_calls_used,
            precomputed=self._precompute_independent_tools,
            task_instructions=task_instructions,
        )

        generator_output = self._generator.run(
            GeneratorInput(context=context.model_copy(deep=True))
        )

        # Une passe unique de réflexion, sans ré-exécution d'outils
        reflection_output = self._reflection.run(
            ReflectionInput(
                context=context.model_copy(deep=True),
                generator_output=generator_output.model_copy(deep=True),
            )
        )

        total_metrics = self._aggregate_metrics(
            registry=registry,
            generator_output=generator_output,
            reflection_output=reflection_output,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000, 2),
        )
        return self._validator.build_final_result(
            context=context,
            generator_output=generator_output,
            reflection_output=reflection_output,
            total_metrics=total_metrics,
        )

    def _plan_tool_batch(
        self,
        claim: NormalizedClaim,
        store: EvidenceStore,
        applicable_names: set[str],
    ) -> list[tuple[str, dict[str, Any] | None]]:
        calls: list[tuple[str, dict[str, Any] | None]] = []
        if "analyze_text_lexically" in applicable_names and claim.incident.description.strip():
            calls.append(("analyze_text_lexically", {"text": claim.incident.description}))

        if self._precompute_independent_tools:
            _, prelim_relevance = classify_evidence_relevance(store)
            prelim_map = {r.evidence_id: r.status for r in prelim_relevance}
            has_relevant_pdf = any(
                ev.source_type == "pdf" and prelim_map.get(ev.evidence_id) == "relevant"
                for ev in store.evidences
            )
            has_relevant_image = any(
                ev.source_type == "image" and prelim_map.get(ev.evidence_id) == "relevant"
                for ev in store.evidences
            )
            if "get_svg_analysis" in applicable_names and has_relevant_image:
                calls.append(("get_svg_analysis", {}))
            if has_relevant_pdf:
                for tool_name in ("compare_dates", "compare_amounts"):
                    if tool_name in applicable_names:
                        calls.append((tool_name, {}))
            if "compare_damage_locations" in applicable_names and (
                has_relevant_pdf or has_relevant_image
            ):
                calls.append(("compare_damage_locations", {}))
        else:
            for tool_name in (
                "get_svg_analysis",
                "compare_dates",
                "compare_amounts",
                "compare_damage_locations",
            ):
                if tool_name in applicable_names:
                    calls.append((tool_name, {}))
        return calls

    @staticmethod
    def _aggregate_metrics(
        *,
        registry: EvidenceToolRegistry,
        generator_output: GeneratorOutput,
        reflection_output: ReflectionOutput,
        total_latency_ms: float,
    ) -> AgentExecutionMetrics:
        g = generator_output.metrics or AgentExecutionMetrics()
        r = reflection_output.metrics or AgentExecutionMetrics()
        return AgentExecutionMetrics(
            llm_calls=g.llm_calls + r.llm_calls,
            prompt_tokens=_sum_optional_ints(g.prompt_tokens, r.prompt_tokens),
            completion_tokens=_sum_optional_ints(g.completion_tokens, r.completion_tokens),
            latency_ms=total_latency_ms,
            http_429_count=g.http_429_count + r.http_429_count,
            rate_limit_retries=g.rate_limit_retries + r.rate_limit_retries,
            validation_retries=g.validation_retries + r.validation_retries,
            tool_calls_total=len(registry.calls),
            parallel_tool_calls=registry.parallel_tool_calls,
            cache_hits=registry.cache_hits,
            tool_execution_ms=registry.tool_execution_ms,
            context_chars=g.context_chars + r.context_chars,
        )

