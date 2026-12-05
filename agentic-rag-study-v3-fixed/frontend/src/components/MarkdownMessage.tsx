"use client";

import React, { createContext, useContext, useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark, oneLight } from "react-syntax-highlighter/dist/esm/styles/prism";
import { Check, Copy, FileText } from "lucide-react";
import type { CitationItem, ThemeMode } from "@/types/rag";

interface MarkdownMessageProps {
  content: string;
  citations?: CitationItem[];
  theme: ThemeMode;
  onCitationClick?: (citation: CitationItem) => void;
}

const InsideListContext = createContext(false);

function formatCitationPillLabel(cit: CitationItem): string {
  const shortName =
    cit.file_name.length > 26
      ? `${cit.file_name.slice(0, 23)}…`
      : cit.file_name;
  return `${shortName} · p. ${cit.page_number}`;
}

/**
 * Replace numeric citations like [1], [1][2], [1, 2], or literal [File.pdf · p. X]
 * outside code blocks and math spans with clickable `#cite-<id>` markdown links,
 * deduplicating adjacent pills pointing to the exact same (doc_id, page_number).
 */
function injectCitationLinks(
  markdown: string,
  citations: CitationItem[]
): string {
  if (!markdown || citations.length === 0) return markdown;

  const citationMap = new Map<number, CitationItem>();
  const filePageMap = new Map<string, CitationItem>();
  for (const c of citations) {
    citationMap.set(c.source_id, c);
    const fpKey = `${c.file_name.toLowerCase()}:${c.page_number}`;
    if (!filePageMap.has(fpKey)) {
      filePageMap.set(fpKey, c);
    }
  }

  // Split around fenced code blocks, inline code, and math blocks so brackets inside them stay untouched
  const protectedRegex =
    /(```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$)/g;
  const parts = markdown.split(protectedRegex);

  return parts
    .map((part, index) => {
      if (index % 2 === 1) {
        return part;
      }

      // Pass 1: Replace contiguous numeric citation clusters like [1][2], [1, 2], or [1] [2]
      let updated = part.replace(
        /\[\d+(?:\s*,\s*\d+)*\](?:[ \t]*,?[ \t]*\[\d+(?:\s*,\s*\d+)*\])*/g,
        (cluster) => {
          const idMatches = Array.from(cluster.matchAll(/\d+/g));
          const ids = idMatches
            .map((m) => Number(m[0]))
            .filter((n) => Number.isInteger(n) && citationMap.has(n));

          if (ids.length === 0) return cluster;

          const seenDocPages = new Set<string>();
          const links: string[] = [];
          for (const id of ids) {
            const cit = citationMap.get(id)!;
            const docPageKey = `${cit.doc_id}:${cit.page_number}`;
            if (seenDocPages.has(docPageKey)) continue;
            seenDocPages.add(docPageKey);
            links.push(`[${formatCitationPillLabel(cit)}](#cite-${id})`);
          }
          return links.join(" ");
        }
      );

      // Pass 2: Replace literal [file_name · p. X] markers if emitted directly by the LLM
      updated = updated.replace(
        /\[([^\]\n]+?)\s*[·•-]\s*p(?:age)?\.?\s*(\d+)\](?!\(#cite-)/gi,
        (full, rawFile: string, rawPage: string) => {
          const cleanFile = rawFile.trim().toLowerCase();
          const pageNum = Number(rawPage);
          const matched =
            filePageMap.get(`${cleanFile}:${pageNum}`) ||
            citations.find(
              (c) =>
                c.page_number === pageNum &&
                c.file_name.toLowerCase().includes(cleanFile)
            );
          if (!matched) return full;
          return `[${formatCitationPillLabel(matched)}](#cite-${matched.source_id})`;
        }
      );

      // Pass 3: Deduplicate any remaining adjacent identical (#cite-...) links
      updated = updated.replace(
        /(\[[^\]]+\]\(#cite-(\d+)\))([ \t]*\[[^\]]+\]\(#cite-(\d+)\))+/g,
        (cluster) => {
          const seenDocPages = new Set<string>();
          const uniqueLinks: string[] = [];
          for (const m of cluster.matchAll(/(\[[^\]]+\]\(#cite-(\d+)\))/g)) {
            const linkText = m[1];
            const id = Number(m[2]);
            const cit = citationMap.get(id);
            const key = cit ? `${cit.doc_id}:${cit.page_number}` : String(id);
            if (seenDocPages.has(key)) continue;
            seenDocPages.add(key);
            uniqueLinks.push(linkText);
          }
          return uniqueLinks.join(" ");
        }
      );

      return updated;
    })
    .join("");
}

function extractCitationsFromNode(
  node: React.ReactNode,
  citationMap: Map<number, CitationItem>
): CitationItem[] {
  const found: CitationItem[] = [];
  const seenDocPages = new Set<string>();

  const walk = (item: React.ReactNode) => {
    React.Children.forEach(item, (child) => {
      if (!React.isValidElement(child)) return;
      const props = child.props as {
        href?: unknown;
        children?: React.ReactNode;
      };
      if (typeof props.href === "string" && props.href.startsWith("#cite-")) {
        const id = Number(props.href.slice(6));
        const cit = citationMap.get(id);
        if (cit) {
          const key = `${cit.doc_id}:${cit.page_number}`;
          if (!seenDocPages.has(key)) {
            seenDocPages.add(key);
            found.push(cit);
          }
        }
      }
      if (props.children !== undefined) {
        walk(props.children);
      }
    });
  };

  walk(node);
  return found;
}

function CornerSourceCaption({
  citations,
  onCitationClick,
}: {
  citations: CitationItem[];
  onCitationClick?: (citation: CitationItem) => void;
}) {
  if (citations.length === 0) return null;

  const grouped: Array<{
    doc_id: string;
    file_name: string;
    pages: number[];
    byPage: Map<number, CitationItem>;
  }> = [];
  const groupMap = new Map<string, (typeof grouped)[number]>();

  for (const cit of citations) {
    let group = groupMap.get(cit.doc_id);
    if (!group) {
      group = {
        doc_id: cit.doc_id,
        file_name: cit.file_name,
        pages: [],
        byPage: new Map<number, CitationItem>(),
      };
      groupMap.set(cit.doc_id, group);
      grouped.push(group);
    }
    if (!group.byPage.has(cit.page_number)) {
      group.byPage.set(cit.page_number, cit);
      group.pages.push(cit.page_number);
    }
  }

  for (const group of grouped) {
    group.pages.sort((a, b) => a - b);
  }

  return (
    <div className="mt-1 flex flex-wrap justify-end gap-x-3 gap-y-0.5 text-[11px] text-[var(--text-muted)]">
      {grouped.map((g) => (
        <span key={g.doc_id} className="inline-flex items-center gap-1">
          <span>Fetched from {g.file_name} ·</span>
          {g.pages.map((pageNum, idx) => {
            const target = g.byPage.get(pageNum)!;
            return (
              <React.Fragment key={pageNum}>
                {idx > 0 && <span>,</span>}
                <button
                  type="button"
                  onClick={() => onCitationClick?.(target)}
                  className="hover:text-[var(--accent-blue)] transition-colors cursor-pointer underline decoration-[var(--border-pill)] underline-offset-2"
                >
                  p. {pageNum}
                </button>
              </React.Fragment>
            );
          })}
        </span>
      ))}
    </div>
  );
}

function CodeBlock({
  language,
  code,
  theme,
}: {
  language: string;
  code: string;
  theme: ThemeMode;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard denial
    }
  };

  return (
    <div className="my-3 overflow-hidden rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3.5 py-1.5 text-xs text-[var(--text-muted)]">
        <span className="font-mono-code lowercase">{language || "code"}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs hover:bg-[var(--bg-surface-hover)] hover:text-[var(--text-primary)] transition-colors"
        >
          {copied ? (
            <>
              <Check className="h-3.5 w-3.5 text-emerald-400" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3.5 w-3.5" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <SyntaxHighlighter
        language={language || "text"}
        style={theme === "dark" ? oneDark : oneLight}
        customStyle={{
          margin: 0,
          padding: "0.9rem 1rem",
          fontSize: "14px",
          lineHeight: "1.55",
          background: "transparent",
          fontFamily: "var(--font-jetbrains-mono), monospace",
        }}
        wrapLongLines
      >
        {code}
      </SyntaxHighlighter>
    </div>
  );
}

function ParagraphBlock({
  children,
  citationMap,
  onCitationClick,
}: {
  children: React.ReactNode;
  citationMap: Map<number, CitationItem>;
  onCitationClick?: (citation: CitationItem) => void;
}) {
  const insideList = useContext(InsideListContext);
  const blockCitations = useMemo(
    () => (insideList ? [] : extractCitationsFromNode(children, citationMap)),
    [insideList, children, citationMap]
  );

  return (
    <div>
      <p>{children}</p>
      {!insideList && (
        <CornerSourceCaption
          citations={blockCitations}
          onCitationClick={onCitationClick}
        />
      )}
    </div>
  );
}

function ListBlock({
  ordered,
  children,
  citationMap,
  onCitationClick,
}: {
  ordered: boolean;
  children: React.ReactNode;
  citationMap: Map<number, CitationItem>;
  onCitationClick?: (citation: CitationItem) => void;
}) {
  const parentInsideList = useContext(InsideListContext);
  const blockCitations = useMemo(
    () =>
      parentInsideList ? [] : extractCitationsFromNode(children, citationMap),
    [parentInsideList, children, citationMap]
  );

  const ListTag = ordered ? "ol" : "ul";

  return (
    <InsideListContext.Provider value={true}>
      <div>
        <ListTag>{children}</ListTag>
        {!parentInsideList && (
          <CornerSourceCaption
            citations={blockCitations}
            onCitationClick={onCitationClick}
          />
        )}
      </div>
    </InsideListContext.Provider>
  );
}

export function MarkdownMessage({
  content,
  citations = [],
  theme,
  onCitationClick,
}: MarkdownMessageProps) {
  const processedContent = useMemo(
    () => injectCitationLinks(content, citations),
    [content, citations]
  );

  const citationMap = useMemo(() => {
    const map = new Map<number, CitationItem>();
    for (const c of citations) {
      map.set(c.source_id, c);
    }
    return map;
  }, [citations]);

  return (
    <div className="rag-prose break-words">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          p({ children }) {
            return (
              <ParagraphBlock
                citationMap={citationMap}
                onCitationClick={onCitationClick}
              >
                {children}
              </ParagraphBlock>
            );
          },
          ul({ children }) {
            return (
              <ListBlock
                ordered={false}
                citationMap={citationMap}
                onCitationClick={onCitationClick}
              >
                {children}
              </ListBlock>
            );
          },
          ol({ children }) {
            return (
              <ListBlock
                ordered={true}
                citationMap={citationMap}
                onCitationClick={onCitationClick}
              >
                {children}
              </ListBlock>
            );
          },
          a({ href, children, ...props }) {
            if (href && href.startsWith("#cite-")) {
              const id = Number(href.replace("#cite-", ""));
              const citation = citationMap.get(id);
              if (citation) {
                return (
                  <button
                    type="button"
                    onClick={() => onCitationClick?.(citation)}
                    title={`${citation.file_name} — Page ${citation.page_number} (${citation.section_heading})`}
                    className="mx-0.5 inline-flex items-center gap-1 rounded-full border border-[var(--border-pill)] bg-[var(--bg-pill)] px-2 py-0.5 align-baseline text-xs font-medium leading-tight text-[var(--text-pill)] hover:border-[var(--border-pill-hover)] hover:text-[var(--text-pill-hover)] transition-colors cursor-pointer"
                  >
                    <FileText className="h-3 w-3 shrink-0 opacity-75" />
                    <span>{children}</span>
                  </button>
                );
              }
            }
            return (
              <a
                href={href}
                target="_blank"
                rel="noreferrer"
                className="text-[var(--accent-blue)] underline underline-offset-2"
                {...props}
              >
                {children}
              </a>
            );
          },
          code({ className, children, ...props }) {
            const raw = String(children ?? "");
            const match = /language-(\w+)/.exec(className || "");
            const isBlock = Boolean(match) || raw.includes("\n");
            if (isBlock) {
              return (
                <CodeBlock
                  language={match?.[1] || "text"}
                  code={raw.replace(/\n$/, "")}
                  theme={theme}
                />
              );
            }
            return (
              <code className={className} {...props}>
                {children}
              </code>
            );
          },
        }}
      >
        {processedContent}
      </ReactMarkdown>
    </div>
  );
}
