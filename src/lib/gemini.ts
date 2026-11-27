import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { PDFParse } from 'pdf-parse';
import mammoth from 'mammoth';

export const MAX_DOCUMENT_PAGES = 500;
export const GEMINI_FAST_TEXT_MODEL = 'gemini-3.1-flash-lite';
export const GEMINI_TEXT_MODEL = 'gemini-4-hydrogen';
export const GEMINI_FALLBACK_TEXT_MODEL = 'gemini-3.1-flash-lite';
export const GEMINI_EMBEDDING_MODEL = 'gemini-embedding-2';

let cachedAi: GoogleGenAI | null = null;

export class AiServiceError extends Error {
  statusCode: number;

  constructor(message: string, statusCode = 502, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'AiServiceError';
    this.statusCode = statusCode;
  }
}

export function isGeminiConfigured(): boolean {
  return Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());
}

export function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new AiServiceError(
      'GEMINI_API_KEY is not configured in environment secrets. Please configure it in Settings > Secrets.',
      503
    );
  }
  if (!cachedAi) {
    cachedAi = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }
  return cachedAi;
}

function sleep(ms: number) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractErrorDetails(err: unknown): { statusCode: number; rawMessage: string } {
  const anyErr = err as { status?: number; code?: number; message?: string } | undefined;
  let statusCode = Number(anyErr?.status || anyErr?.code || 0);
  let rawMessage = anyErr?.message || (typeof err === 'string' ? err : 'AI request failed.');

  const jsonStart = rawMessage.indexOf('{');
  if (jsonStart !== -1) {
    try {
      const parsed = JSON.parse(rawMessage.slice(jsonStart)) as {
        error?: { code?: number; message?: string; status?: string };
      };
      if (parsed?.error?.code && !statusCode) {
        statusCode = Number(parsed.error.code);
      }
      if (parsed?.error?.message) {
        rawMessage = parsed.error.message;
      }
    } catch {
      // Keep original string if not valid JSON
    }
  }

  return {
    statusCode: Number.isFinite(statusCode) && statusCode >= 400 ? statusCode : 502,
    rawMessage,
  };
}

function isRetryableOrFallbackError(err: unknown): boolean {
  const { statusCode, rawMessage } = extractErrorDetails(err);
  const msg = rawMessage.toLowerCase();
  return (
    statusCode === 503 ||
    statusCode === 429 ||
    statusCode === 500 ||
    statusCode === 504 ||
    msg.includes('unavailable') ||
    msg.includes('high demand') ||
    msg.includes('overloaded') ||
    msg.includes('resource_exhausted') ||
    msg.includes('temporarily')
  );
}

async function generateWithResilience({
  contents,
  systemInstruction,
  responseMimeType,
  responseSchema,
  thinkingLevel = ThinkingLevel.LOW,
  preferFastModel = true,
}: {
  contents: unknown;
  systemInstruction?: string;
  responseMimeType?: string;
  responseSchema?: Record<string, unknown>;
  thinkingLevel?: ThinkingLevel;
  preferFastModel?: boolean;
}) {
  const ai = getGeminiClient();

  const modelsToTry = preferFastModel
    ? [
        { model: GEMINI_FAST_TEXT_MODEL, attempts: 2, thinking: thinkingLevel || ThinkingLevel.MINIMAL },
        {
          model: GEMINI_TEXT_MODEL,
          attempts: 1,
          thinking:
            !thinkingLevel || thinkingLevel === ThinkingLevel.MINIMAL
              ? ThinkingLevel.LOW
              : thinkingLevel,
        },
      ]
    : [
        {
          model: GEMINI_TEXT_MODEL,
          attempts: 2,
          thinking:
            !thinkingLevel || thinkingLevel === ThinkingLevel.MINIMAL
              ? ThinkingLevel.LOW
              : thinkingLevel,
        },
        { model: GEMINI_FALLBACK_TEXT_MODEL, attempts: 1, thinking: thinkingLevel || ThinkingLevel.MINIMAL },
      ];

  let lastError: unknown = null;

  for (const candidate of modelsToTry) {
    for (let attempt = 0; attempt < candidate.attempts; attempt += 1) {
      try {
        return await ai.models.generateContent({
          model: candidate.model,
          contents: contents as never,
          config: {
            ...(systemInstruction ? { systemInstruction } : {}),
            ...(responseMimeType ? { responseMimeType } : {}),
            ...(responseSchema ? { responseSchema: responseSchema as never } : {}),
            thinkingConfig: { thinkingLevel: candidate.thinking },
          },
        });
      } catch (err) {
        lastError = err;
        if (!isRetryableOrFallbackError(err)) {
          break;
        }
        if (attempt < candidate.attempts - 1) {
          const jitter = Math.floor(Math.random() * 150);
          await sleep(250 * Math.pow(2, attempt) + jitter);
        } else {
          console.warn(
            `Model ${candidate.model} unavailable after ${candidate.attempts} attempt(s); trying next option.`
          );
        }
      }
    }
    if (lastError && !isRetryableOrFallbackError(lastError)) {
      break;
    }
  }

  const { statusCode, rawMessage } = extractErrorDetails(lastError);
  if (statusCode === 503) {
    throw new AiServiceError(
      'AI models are currently experiencing a temporary demand spike. Please retry in a few seconds.',
      503,
      { cause: lastError }
    );
  }
  if (statusCode === 429) {
    throw new AiServiceError(
      'AI rate limit reached temporarily. Please wait a moment and try again.',
      429,
      { cause: lastError }
    );
  }
  throw new AiServiceError(rawMessage, statusCode, { cause: lastError });
}

export async function generateStructuredJson<T>({
  systemInstruction,
  contents,
  responseSchema,
  thinkingLevel = ThinkingLevel.LOW,
  preferFastModel = true,
}: {
  systemInstruction: string;
  contents: string;
  responseSchema: Record<string, unknown>;
  thinkingLevel?: ThinkingLevel;
  preferFastModel?: boolean;
}): Promise<T> {
  const response = await generateWithResilience({
    contents,
    systemInstruction,
    responseMimeType: 'application/json',
    responseSchema,
    thinkingLevel,
    preferFastModel,
  });

  const raw = (response.text ?? '').trim();
  if (!raw) {
    throw new AiServiceError('AI model returned an empty response.', 502);
  }

  try {
    return JSON.parse(raw) as T;
  } catch (err) {
    console.error('Failed to parse JSON output from Gemini:', raw.slice(0, 400));
    throw new AiServiceError('AI returned malformed structured output.', 502, { cause: err });
  }
}

export async function embedText(text: string): Promise<number[] | null> {
  if (!isGeminiConfigured() || !text.trim()) return null;
  try {
    const ai = getGeminiClient();
    const res = await ai.models.embedContent({
      model: GEMINI_EMBEDDING_MODEL,
      contents: text.slice(0, 6000),
    });
    const values = res.embeddings?.[0]?.values;
    return Array.isArray(values) ? values : null;
  } catch (err) {
    console.warn('Embedding call failed, falling back to lexical retrieval for chunk:', err);
    return null;
  }
}

export function cosineSimilarity(a: number[] | null | undefined, b: number[] | null | undefined): number {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export function chunkText(text: string, chunkSize = 1100, overlap = 180): string[] {
  const cleaned = text.replace(/\r\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  if (!cleaned) return [];
  if (cleaned.length <= chunkSize) return [cleaned];

  const chunks: string[] = [];
  let start = 0;
  while (start < cleaned.length) {
    let end = Math.min(start + chunkSize, cleaned.length);
    if (end < cleaned.length) {
      const breakAt = cleaned.lastIndexOf('\n', end);
      const spaceAt = cleaned.lastIndexOf(' ', end);
      const splitPoint = breakAt > start + chunkSize * 0.5 ? breakAt : spaceAt;
      if (splitPoint > start + chunkSize * 0.4) {
        end = splitPoint;
      }
    }
    const piece = cleaned.slice(start, end).trim();
    if (piece) chunks.push(piece);
    if (end >= cleaned.length) break;
    start = Math.max(end - overlap, start + 1);
  }
  return chunks;
}

export async function extractDocumentPages({
  buffer,
  fileType,
  mimeType,
  filename,
}: {
  buffer: Buffer;
  fileType: string;
  mimeType: string;
  filename: string;
}): Promise<Array<{ pageNumber: number; text: string }>> {
  const upper = fileType.toUpperCase();

  if (upper === 'TXT' || upper === 'MD' || upper === 'CSV') {
    const raw = buffer.toString('utf8').trim();
    if (!raw) {
      throw new AiServiceError(
        `No readable text found in "${filename}". Please upload a file with text content.`,
        400
      );
    }
    const formFeedPages = raw.includes('\f')
      ? raw
          .split(/\f+/)
          .map((s) => s.trim())
          .filter(Boolean)
      : [];
    const targetChunkLen = raw.length > 2600 * MAX_DOCUMENT_PAGES ? 5200 : 2600;
    const parts = formFeedPages.length > 1 ? formFeedPages : chunkText(raw, targetChunkLen, 0);
    if (parts.length > MAX_DOCUMENT_PAGES) {
      throw new AiServiceError(
        `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages (this file has ${parts.length} pages).`,
        400
      );
    }
    return parts.map((text, idx) => ({
      pageNumber: idx + 1,
      text,
    }));
  }

  if (upper === 'PDF') {
    const parser = new PDFParse({ data: buffer });
    try {
      const parsed = await parser.getText();
      const rawPageCount = Number(parsed.total || parsed.pages?.length || 0);
      if (rawPageCount > MAX_DOCUMENT_PAGES) {
        throw new AiServiceError(
          `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages. "${filename}" has ${rawPageCount} pages.`,
          400
        );
      }

      const nonEmptyPages = (parsed.pages || [])
        .map((p, idx) => ({
          pageNumber: p.num || idx + 1,
          text: (p.text || '').trim(),
        }))
        .filter((p) => p.text.length > 0);

      const extractedCharCount = nonEmptyPages.reduce((acc, p) => acc + p.text.length, 0);

      if (nonEmptyPages.length > 0 && extractedCharCount >= 50) {
        if (nonEmptyPages.length > MAX_DOCUMENT_PAGES) {
          throw new AiServiceError(
            `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages. "${filename}" has ${nonEmptyPages.length} pages.`,
            400
          );
        }
        return nonEmptyPages;
      }

      const fullText = (parsed.text || '').trim();
      if (fullText.length >= 50) {
        const targetChunkLen = fullText.length > 2600 * MAX_DOCUMENT_PAGES ? 5200 : 2600;
        const split = chunkText(fullText, targetChunkLen, 0);
        if (split.length > MAX_DOCUMENT_PAGES) {
          throw new AiServiceError(
            `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages. "${filename}" exceeds ${MAX_DOCUMENT_PAGES} pages.`,
            400
          );
        }
        return split.map((text, idx) => ({
          pageNumber: idx + 1,
          text,
        }));
      }

      // Fallback OCR for scanned / image-based PDFs via Gemini multimodal document understanding
      if (isGeminiConfigured() && buffer.length > 0 && buffer.length <= 20 * 1024 * 1024) {
        const ocrResponse = await generateWithResilience({
          preferFastModel: true,
          thinkingLevel: ThinkingLevel.LOW,
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: mimeType || 'application/pdf',
                  data: buffer.toString('base64'),
                },
              },
              {
                text: `Transcribe ALL readable text, headings, tables, equations, code, and labels from every page of "${filename}" verbatim in plain text. Prefix each page with ===PAGE N=== (e.g. ===PAGE 1===). Do not summarize or invent anything absent from the document.`,
              },
            ],
          },
        });
        const ocrRaw = (ocrResponse.text ?? '').trim();
        if (ocrRaw.length >= 25) {
          const markerRegex = /===\s*PAGE\s+(\d+)\s*===/gi;
          const matches = Array.from(ocrRaw.matchAll(markerRegex));
          if (matches.length > 0) {
            const ocrPages: Array<{ pageNumber: number; text: string }> = [];
            for (let i = 0; i < matches.length; i += 1) {
              const start = (matches[i].index ?? 0) + matches[i][0].length;
              const end = i + 1 < matches.length ? matches[i + 1].index ?? ocrRaw.length : ocrRaw.length;
              const pageNum = Math.min(MAX_DOCUMENT_PAGES, Math.max(1, Number(matches[i][1]) || i + 1));
              const pageText = ocrRaw.slice(start, end).trim();
              if (pageText) {
                ocrPages.push({ pageNumber: pageNum, text: pageText });
              }
            }
            if (ocrPages.length > 0) {
              return ocrPages;
            }
          }
          const fallbackSplit = chunkText(ocrRaw, 2600, 0).slice(0, MAX_DOCUMENT_PAGES);
          if (fallbackSplit.length > 0) {
            return fallbackSplit.map((text, idx) => ({ pageNumber: idx + 1, text }));
          }
        }
      }

      throw new AiServiceError(
        `No readable text could be extracted from "${filename}". If it is a scanned PDF, ensure pages are clear or under 20 MB.`,
        400
      );
    } finally {
      await parser.destroy().catch(() => undefined);
    }
  }

  if (upper === 'DOCX') {
    const result = await mammoth.extractRawText({ buffer });
    const fullText = (result.value || '').trim();
    if (fullText.length < 10) {
      throw new AiServiceError(`No readable text found in DOCX file "${filename}".`, 400);
    }
    const targetChunkLen = fullText.length > 2600 * MAX_DOCUMENT_PAGES ? 5200 : 2600;
    const split = chunkText(fullText, targetChunkLen, 0);
    if (split.length > MAX_DOCUMENT_PAGES) {
      throw new AiServiceError(
        `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages. "${filename}" exceeds ${MAX_DOCUMENT_PAGES} pages (~${split.length} pages).`,
        400
      );
    }
    return split.map((text, idx) => ({
      pageNumber: idx + 1,
      text,
    }));
  }

  if (upper === 'PNG' || upper === 'JPG' || upper === 'JPEG') {
    if (!isGeminiConfigured()) {
      return [
        {
          pageNumber: 1,
          text: `[Uploaded Image: ${filename}] Visual extraction requires a configured Gemini API key.`,
        },
      ];
    }
    const response = await generateWithResilience({
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: mimeType || 'image/png',
              data: buffer.toString('base64'),
            },
          },
          {
            text: 'Extract all readable text, headings, labels, equations, diagrams, and key visual facts from this image accurately in plain text.',
          },
        ],
      },
      thinkingLevel: ThinkingLevel.LOW,
    });
    const extracted = (response.text ?? '').trim() || `[Uploaded Image: ${filename}]`;
    return [{ pageNumber: 1, text: extracted }];
  }

  throw new Error(`Unsupported file type: ${fileType}`);
}

export { Type };
