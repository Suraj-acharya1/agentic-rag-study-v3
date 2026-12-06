"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Compass, RotateCcw, Sparkles } from "lucide-react";
import { useLowPower3D } from "@/lib/useLowPower3D";
import type { GalaxyChunkPoint, SearchHit } from "@/types/rag";

interface KnowledgeGalaxyProps {
  chunks: GalaxyChunkPoint[];
  searchHits: SearchHit[];
  query: string;
  lowPower?: boolean;
  expanded?: boolean;
  onSelectChunk?: (chunk: GalaxyChunkPoint) => void;
}

const SUBJECT_PALETTE = [
  "#38BDF8",
  "#A78BFA",
  "#34D399",
  "#FB923C",
  "#F472B6",
  "#FACC15",
  "#2DD4BF",
];

function colorForSubject(subject: string): string {
  let hash = 0;
  for (let i = 0; i < subject.length; i += 1) {
    hash = (hash * 31 + subject.charCodeAt(i)) | 0;
  }
  return SUBJECT_PALETTE[Math.abs(hash) % SUBJECT_PALETTE.length];
}

interface ProjectedPoint {
  chunk: GalaxyChunkPoint;
  sx: number;
  sy: number;
  depth: number;
  radius: number;
  isHit: boolean;
  rrfScore: number;
}

/**
 * Interactive 60fps Canvas 3D Knowledge Galaxy displaying indexed chunks clustered
 * by Subject; active search hits light up electric blue and link to the Query node.
 */
export function KnowledgeGalaxy({
  chunks,
  searchHits,
  query,
  lowPower,
  expanded = false,
  onSelectChunk,
}: KnowledgeGalaxyProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const autoLowPower = useLowPower3D(lowPower);

  const yawRef = useRef(0.45);
  const pitchRef = useRef(0.26);
  const zoomRef = useRef(1.0);
  const dragRef = useRef<{
    active: boolean;
    x: number;
    y: number;
    moved: boolean;
  }>({ active: false, x: 0, y: 0, moved: false });

  const projectedRef = useRef<ProjectedPoint[]>([]);
  const [hovered, setHovered] = useState<GalaxyChunkPoint | null>(null);

  const hitScoreMap = useMemo(() => {
    const map = new Map<string, number>();
    for (const hit of searchHits) {
      map.set(hit.child_id, hit.rrf_score);
    }
    return map;
  }, [searchHits]);

  const subjectLegend = useMemo(() => {
    const seen = new Map<string, string>();
    for (const ch of chunks) {
      if (!seen.has(ch.subject)) {
        seen.set(ch.subject, colorForSubject(ch.subject));
      }
    }
    return Array.from(seen.entries()).slice(0, 7);
  }, [chunks]);

  // Merge any search hits not yet present in base chunks so highlighted hits always appear
  const mergedPoints = useMemo(() => {
    const byId = new Map<string, GalaxyChunkPoint>();
    for (const ch of chunks) {
      byId.set(ch.child_id, ch);
    }
    searchHits.forEach((hit, idx) => {
      if (!byId.has(hit.child_id)) {
        const angle = (idx / Math.max(1, searchHits.length)) * Math.PI * 2;
        byId.set(hit.child_id, {
          child_id: hit.child_id,
          parent_id: hit.parent_id,
          doc_id: hit.doc_id,
          subject: hit.subject,
          file_name: hit.file_name,
          page_number: hit.page_number,
          heading: hit.heading,
          token_count: 100,
          x: Math.cos(angle) * 0.55,
          y: ((idx % 3) - 1) * 0.25,
          z: Math.sin(angle) * 0.55,
        });
      }
    });
    return Array.from(byId.values());
  }, [chunks, searchHits]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    const start = performance.now();

    const draw = (now: number) => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = Math.max(260, Math.round(rect.width));
      const height = Math.max(200, Math.round(rect.height));

      if (
        canvas.width !== Math.round(width * dpr) ||
        canvas.height !== Math.round(height * dpr)
      ) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      if (!autoLowPower && !dragRef.current.active) {
        yawRef.current += 0.0028;
      }

      const cosY = Math.cos(yawRef.current);
      const sinY = Math.sin(yawRef.current);
      const cosX = Math.cos(pitchRef.current);
      const sinX = Math.sin(pitchRef.current);
      const fov = 2.65;
      const baseScale = Math.min(width, height) * 0.48 * zoomRef.current;
      const cx = width / 2;
      const cy = height / 2;

      const project = (x: number, y: number, z: number) => {
        const rx = x * cosY - z * sinY;
        const rz = x * sinY + z * cosY;
        const ry = y * cosX - rz * sinX;
        const fz = y * sinX + rz * cosX;
        const persp = fov / Math.max(0.45, fov + fz);
        return {
          sx: cx + rx * baseScale * persp,
          sy: cy + ry * baseScale * persp,
          depth: fz,
          persp,
        };
      };

      // Subtle orbital reference ring
      ctx.strokeStyle = "rgba(96, 165, 250, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= 48; i += 1) {
        const a = (i / 48) * Math.PI * 2;
        const p = project(Math.cos(a) * 0.92, 0, Math.sin(a) * 0.92);
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();

      const projected: ProjectedPoint[] = mergedPoints.map((chunk) => {
        const p = project(chunk.x, chunk.y, chunk.z);
        const rrf = hitScoreMap.get(chunk.child_id) ?? -1;
        const isHit = rrf >= 0;
        const radius = (isHit ? 6.2 : 3.4) * p.persp;
        return {
          chunk,
          sx: p.sx,
          sy: p.sy,
          depth: p.depth,
          radius: Math.max(2.0, radius),
          isHit,
          rrfScore: rrf,
        };
      });

      projected.sort((a, b) => b.depth - a.depth);
      projectedRef.current = projected;

      const hasQuery = Boolean(query.trim()) && searchHits.length > 0;
      const queryProj = project(0, 0, 0);
      const pulsePhase = ((now - start) / 1000) * 3.2;

      // Draw beams from Query center to matched SearchHits
      if (hasQuery) {
        for (const item of projected) {
          if (!item.isHit) continue;
          const grad = ctx.createLinearGradient(
            queryProj.sx,
            queryProj.sy,
            item.sx,
            item.sy
          );
          grad.addColorStop(0, "rgba(147, 197, 253, 0.85)");
          grad.addColorStop(1, "rgba(59, 130, 246, 0.35)");
          ctx.strokeStyle = grad;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(queryProj.sx, queryProj.sy);
          ctx.lineTo(item.sx, item.sy);
          ctx.stroke();
        }
      }

      // Render points back-to-front
      for (const item of projected) {
        const subjColor = colorForSubject(item.chunk.subject);
        if (item.isHit) {
          const haloRadius =
            item.radius + (autoLowPower ? 5 : 4 + 3.5 * Math.sin(pulsePhase));
          ctx.fillStyle = "rgba(59, 130, 246, 0.24)";
          ctx.beginPath();
          ctx.arc(item.sx, item.sy, haloRadius, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = "#60A5FA";
          ctx.beginPath();
          ctx.arc(item.sx, item.sy, item.radius, 0, Math.PI * 2);
          ctx.fill();

          ctx.strokeStyle = "#EFF6FF";
          ctx.lineWidth = 1.25;
          ctx.stroke();
        } else {
          ctx.globalAlpha = hasQuery ? 0.34 : 0.82;
          ctx.fillStyle = subjColor;
          ctx.beginPath();
          ctx.arc(item.sx, item.sy, item.radius, 0, Math.PI * 2);
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }
      }

      // Draw central Query beacon when search is active
      if (hasQuery) {
        const qHalo = autoLowPower ? 14 : 13 + 3 * Math.cos(pulsePhase);
        ctx.fillStyle = "rgba(147, 197, 253, 0.25)";
        ctx.beginPath();
        ctx.arc(queryProj.sx, queryProj.sy, qHalo, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#FFFFFF";
        ctx.beginPath();
        ctx.arc(queryProj.sx, queryProj.sy, 6, 0, Math.PI * 2);
        ctx.fill();

        ctx.font = "600 11px Inter, system-ui, sans-serif";
        ctx.fillStyle = "#93C5FD";
        ctx.fillText("Query", queryProj.sx + 9, queryProj.sy + 4);
      }

      ctx.restore();

      if (!autoLowPower) {
        rafId = window.requestAnimationFrame(draw);
      }
    };

    if (autoLowPower) {
      draw(performance.now());
    } else {
      rafId = window.requestAnimationFrame(draw);
    }

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [autoLowPower, hitScoreMap, mergedPoints, query, searchHits.length]);

  const findNearestNode = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best: ProjectedPoint | null = null;
    let bestDist = 15;
    for (const p of projectedRef.current) {
      const d = Math.hypot(p.sx - px, p.sy - py);
      if (d <= bestDist) {
        best = p;
        bestDist = d;
      }
    }
    return best?.chunk || null;
  };

  return (
    <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]/85 p-3 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 font-medium text-[var(--text-primary)]">
          <Compass className="h-4 w-4 text-[var(--accent-blue)]" />
          <span>3D Knowledge Galaxy</span>
          <span className="rounded-full bg-[var(--bg-surface)] px-2 py-0.5 text-[11px] font-normal text-[var(--text-muted)]">
            {mergedPoints.length} chunks
            {searchHits.length > 0 ? ` · ${searchHits.length} matched` : ""}
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            yawRef.current = 0.45;
            pitchRef.current = 0.26;
            zoomRef.current = 1.0;
          }}
          className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] px-2 py-1 text-[11px] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
        >
          <RotateCcw className="h-3 w-3" />
          <span>Reset view</span>
        </button>
      </div>

      {/* Subject Color Legend */}
      {subjectLegend.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)]">
          {subjectLegend.map(([subj, color]) => (
            <span key={subj} className="inline-flex items-center gap-1.5">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: color }}
              />
              <span>{subj}</span>
            </span>
          ))}
          {searchHits.length > 0 && (
            <span className="inline-flex items-center gap-1 text-[#60A5FA] font-medium">
              <Sparkles className="h-3 w-3" />
              <span>Retrieved</span>
            </span>
          )}
        </div>
      )}

      <div className={`relative w-full overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[#090b10] ${expanded ? "h-[380px] sm:h-[460px]" : "h-[230px] sm:h-[260px]"}`}>
        {mergedPoints.length === 0 ? (
          <div className="flex h-full items-center justify-center text-xs text-slate-400">
            Upload documents to populate your 3D Knowledge Galaxy.
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            onPointerDown={(e) => {
              dragRef.current = {
                active: true,
                x: e.clientX,
                y: e.clientY,
                moved: false,
              };
            }}
            onPointerMove={(e) => {
              if (dragRef.current.active) {
                const dx = e.clientX - dragRef.current.x;
                const dy = e.clientY - dragRef.current.y;
                if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
                  dragRef.current.moved = true;
                }
                yawRef.current += dx * 0.008;
                pitchRef.current = Math.max(
                  -1.2,
                  Math.min(1.2, pitchRef.current + dy * 0.008)
                );
                dragRef.current.x = e.clientX;
                dragRef.current.y = e.clientY;
                return;
              }
              setHovered(findNearestNode(e.clientX, e.clientY));
            }}
            onPointerUp={(e) => {
              const wasClick = !dragRef.current.moved;
              dragRef.current.active = false;
              if (wasClick) {
                const hitChunk = findNearestNode(e.clientX, e.clientY);
                if (hitChunk) {
                  onSelectChunk?.(hitChunk);
                }
              }
            }}
            onPointerLeave={() => {
              dragRef.current.active = false;
              setHovered(null);
            }}
            onWheel={(e) => {
              e.preventDefault();
              zoomRef.current = Math.max(
                0.6,
                Math.min(2.1, zoomRef.current - e.deltaY * 0.001)
              );
            }}
            className="h-full w-full cursor-grab active:cursor-grabbing touch-none"
          />
        )}

        {hovered && (
          <div className="pointer-events-none absolute bottom-2.5 left-2.5 right-2.5 flex items-center justify-between rounded-xl border border-slate-700/80 bg-slate-950/90 px-3 py-1.5 text-[11px] text-slate-200 backdrop-blur-md">
            <span className="truncate font-medium">
              [{hovered.subject}] {hovered.file_name} · p. {hovered.page_number}
            </span>
            <span className="ml-2 shrink-0 text-[#60A5FA]">
              Click to open
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
