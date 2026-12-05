"use client";

import React, { useMemo, useState } from "react";
import { CheckCircle2, Cpu, Loader2, Sparkles } from "lucide-react";
import type { TraceStep } from "@/types/rag";

interface AgentPipelineGraphProps {
  traces: TraceStep[];
  isStreaming?: boolean;
}

interface StageSpec {
  id: string;
  label: string;
  shortDesc: string;
}

const STAGES: StageSpec[] = [
  { id: "query", label: "Query", shortDesc: "Student prompt received" },
  {
    id: "contextualizer",
    label: "Contextualizer",
    shortDesc: "Follow-up & subject scoping",
  },
  { id: "retriever", label: "Retriever", shortDesc: "Qdrant + BM25 + Full-Doc" },
  { id: "reranker", label: "Reranker", shortDesc: "Cross-encoder + Parent hydration" },
  { id: "grader", label: "Grader", shortDesc: "CRAG evidence verification" },
  { id: "answer", label: "Answer", shortDesc: "Grounded cited synthesis" },
];

function nodeToStageId(node: string): string {
  switch (node) {
    case "contextualize_query":
    case "subject_router":
      return "contextualizer";
    case "full_doc_loader":
    case "two_hop_retriever":
    case "query_decomposer":
    case "hybrid_retriever":
      return "retriever";
    case "reranker":
      return "reranker";
    case "crag_grader":
    case "query_rewriter":
      return "grader";
    case "grounded_synthesizer":
      return "answer";
    default:
      return "query";
  }
}

function summarizeStageTraces(stageId: string, traces: TraceStep[]): string {
  const matching = traces.filter((t) => nodeToStageId(t.node) === stageId);
  if (stageId === "query") return "Prompt dispatched to agent pipeline.";
  if (matching.length === 0) return "Waiting in pipeline…";

  const details: string[] = [];
  for (const step of matching) {
    if (step.node === "contextualize_query") {
      details.push(
        step.contextualized
          ? `Contextualized: "${step.rewritten_query || ""}"`
          : "Standalone query"
      );
    } else if (step.node === "subject_router") {
      details.push(`Subject scope: ${step.target_subject || "All"}`);
    } else if (step.node === "full_doc_loader") {
      details.push(`Fast Full-Doc loaded ${step.passages_count ?? 0} page(s)`);
    } else if (step.node === "hybrid_retriever") {
      details.push(`Fused ${step.candidates_count ?? 0} hybrid candidates`);
    } else if (step.node === "two_hop_retriever") {
      details.push(`Cross-PDF hop retrieved ${step.passages_count ?? 0} passages`);
    } else if (step.node === "reranker") {
      details.push(`Top ${step.passages_count ?? 0} parent passages hydrated`);
    } else if (step.node === "crag_grader") {
      details.push(
        step.is_relevant
          ? "Relevance verified ✓"
          : `CRAG retry: ${step.reason || "broadening"}`
      );
    } else if (step.node === "query_rewriter") {
      details.push(`Query rewrite retry #${step.retry_count ?? 1}`);
    } else if (step.node === "grounded_synthesizer") {
      details.push(
        `${step.model || "LLM"} · ${step.citations_count ?? 0} verified citations`
      );
    }
  }
  return details.join(" · ");
}

/**
 * Interactive 6-node visual brain pipeline graph driven live by SSE trace events.
 */
export function AgentPipelineGraph({
  traces,
  isStreaming = false,
}: AgentPipelineGraphProps) {
  const [selectedStage, setSelectedStage] = useState<string>("answer");

  const { completedSet, activeStageId } = useMemo(() => {
    const done = new Set<string>(["query"]);
    let latest = "query";
    for (const step of traces) {
      const sid = nodeToStageId(step.node);
      done.add(sid);
      latest = sid;
    }
    const order = STAGES.map((s) => s.id);
    const latestIdx = order.indexOf(latest);
    const active =
      isStreaming && latestIdx >= 0 && latestIdx < order.length - 1
        ? order[latestIdx + 1]
        : isStreaming
          ? latest
          : "";
    return { completedSet: done, activeStageId: active };
  }, [traces, isStreaming]);

  const effectiveSelected =
    selectedStage && (completedSet.has(selectedStage) || activeStageId === selectedStage)
      ? selectedStage
      : activeStageId || Array.from(completedSet).pop() || "query";

  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/70 p-3 space-y-2.5">
      <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--text-primary)]">
          <Cpu className="h-3.5 w-3.5 text-[var(--accent-blue)]" />
          <span>Agent Brain Pipeline</span>
        </span>
        <span>Tap a node to inspect</span>
      </div>

      {/* Responsive wrapping 6-node pipeline so "Answer" is never clipped */}
      <div className="flex flex-wrap items-center gap-1.5 pb-1">
        {STAGES.map((stage, idx) => {
          const isDone = completedSet.has(stage.id);
          const isActive = activeStageId === stage.id;
          const isSelected = effectiveSelected === stage.id;

          return (
            <React.Fragment key={stage.id}>
              <button
                type="button"
                onClick={() => setSelectedStage(stage.id)}
                className={`group relative flex shrink-0 items-center gap-1 rounded-xl border px-2 py-1 text-left transition-all cursor-pointer ${
                  isActive
                    ? "border-[var(--accent-blue)] bg-[var(--accent-blue)]/18 text-[var(--text-primary)] shadow-[0_0_16px_rgba(59,130,246,0.38)]"
                    : isDone
                      ? "border-emerald-500/40 bg-emerald-500/10 text-[var(--text-primary)]"
                      : "border-[var(--border-subtle)] bg-[var(--bg-surface)]/55 text-[var(--text-muted)] opacity-65"
                } ${isSelected ? "ring-1 ring-[var(--accent-blue)]" : ""}`}
              >
                {isActive ? (
                  <Loader2 className="h-3 w-3 shrink-0 animate-spin text-[var(--accent-blue)]" />
                ) : isDone ? (
                  <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-500" />
                ) : (
                  <Sparkles className="h-3 w-3 shrink-0 opacity-50" />
                )}
                <span className="text-[11px] font-medium whitespace-nowrap">
                  {stage.label}
                </span>
              </button>

              {idx < STAGES.length - 1 && (
                <div
                  className={`h-0.5 w-2 shrink-0 rounded-full transition-colors ${
                    isDone ? "bg-[var(--accent-blue)]/70" : "bg-[var(--border-subtle)]"
                  }`}
                />
              )}
            </React.Fragment>
          );
        })}
      </div>

      {/* Detail readout for selected node */}
      <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/80 px-3 py-2 text-[11px]">
        <div className="font-medium text-[var(--text-primary)]">
          {STAGES.find((s) => s.id === effectiveSelected)?.label} —{" "}
          <span className="font-normal text-[var(--text-muted)]">
            {STAGES.find((s) => s.id === effectiveSelected)?.shortDesc}
          </span>
        </div>
        <div className="mt-0.5 text-[var(--accent-blue)]">
          {summarizeStageTraces(effectiveSelected, traces)}
        </div>
      </div>
    </div>
  );
}
