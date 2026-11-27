import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';

import { requireAuth } from './src/middleware/auth.ts';
import {
  AiServiceError,
  chunkText,
  extractDocumentPages,
  isGeminiConfigured,
  MAX_DOCUMENT_PAGES,
} from './src/lib/gemini.ts';
import {
  rankChunksFast,
  type RetrievedChunk,
  sampleFullDocumentCoverage,
  synthesizeDecisionReportFromChunks,
  synthesizeDocumentBundleFromChunks,
  synthesizeKnowledgeGraphFromChunks,
  synthesizeLearningJourneyFromChunks,
  synthesizeQuizFromChunks,
  synthesizeOverviewFromChunks,
  synthesizeResearchAnalysisFromChunks,
  synthesizeTopicSkimmingFromChunks,
} from './src/lib/knowledgeService.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_EXTENSIONS = new Set(['PDF', 'DOCX', 'TXT', 'PNG', 'JPG', 'JPEG']);
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_UPLOAD_BYTES },
});

function sendApiError(res: express.Response, status: number, code: string, message: string) {
  return res.status(status).json({ error: { code, message } });
}

function sendCaughtError(
  res: express.Response,
  err: unknown,
  fallbackStatus: number,
  code: string,
  fallbackMessage: string
) {
  if (err instanceof AiServiceError) {
    const aiCode =
      err.statusCode === 503
        ? 'AI_UNAVAILABLE'
        : err.statusCode === 429
          ? 'AI_RATE_LIMITED'
          : code;
    return sendApiError(res, err.statusCode, aiCode, err.message);
  }
  const msg = err instanceof Error && err.message ? err.message : fallbackMessage;
  return sendApiError(res, fallbackStatus, code, msg);
}

function getFileExtensionType(filename: string): string {
  const ext = path.extname(filename || '').replace('.', '').toUpperCase();
  return ext || 'TXT';
}

function normalizeClientChunks(rawChunks: unknown): RetrievedChunk[] {
  if (!Array.isArray(rawChunks)) return [];
  return rawChunks
    .map((c, idx) => {
      const obj = (c || {}) as Record<string, unknown>;
      return {
        id: Number(obj.id ?? idx + 1),
        documentId: String(obj.documentId || obj.document_id || 'doc'),
        filename: String(obj.filename || 'Document'),
        pageNumber: Number(obj.pageNumber ?? obj.page_number ?? 1),
        chunkIndex: Number(obj.chunkIndex ?? obj.chunk_index ?? idx),
        content: String(obj.content || ''),
        score: Number(obj.score ?? 1),
      };
    })
    .filter((c) => c.content.trim().length > 0);
}

function normalizeClientDocs(
  rawDocs: unknown,
  chunks: RetrievedChunk[]
): Array<{ originalFilename: string; totalPages: number }> {
  if (Array.isArray(rawDocs) && rawDocs.length > 0) {
    return rawDocs.map((d) => {
      const obj = (d || {}) as Record<string, unknown>;
      return {
        originalFilename: String(obj.originalFilename || obj.original_filename || 'Document'),
        totalPages: Number(obj.totalPages ?? obj.total_pages ?? 1),
      };
    });
  }
  const byFile = new Map<string, number>();
  for (const c of chunks) {
    byFile.set(c.filename, Math.max(byFile.get(c.filename) || 1, c.pageNumber || 1));
  }
  return Array.from(byFile.entries()).map(([originalFilename, totalPages]) => ({
    originalFilename,
    totalPages,
  }));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '35mb' }));

  app.get('/health', (_req, res) => {
    res.json({
      status: 'ok',
      ai_configured: isGeminiConfigured(),
    });
  });

  const api = express.Router();

  // Stateless Document Text Extraction (client persists extracted chunks in Firebase Firestore)
  api.post('/documents/extract', requireAuth, upload.single('file'), async (req, res) => {
    try {
      const file = req.file;
      if (!file) {
        return sendApiError(res, 400, 'NO_FILE', 'Please attach a file to upload.');
      }
      const fileType = getFileExtensionType(file.originalname);
      if (!ALLOWED_EXTENSIONS.has(fileType)) {
        return sendApiError(
          res,
          400,
          'UNSUPPORTED_FILE',
          'Supported formats are PDF, DOCX, TXT, PNG, JPG, and JPEG.'
        );
      }

      const pages = await extractDocumentPages({
        buffer: file.buffer,
        fileType,
        mimeType: file.mimetype || 'application/octet-stream',
        filename: file.originalname,
      });

      const chunkSize = pages.length > 120 ? 2200 : 1100;
      const chunkOverlap = pages.length > 120 ? 220 : 180;
      let chunkIndex = 0;
      const chunks: Array<{
        page_number: number;
        chunk_index: number;
        content: string;
        token_count: number;
      }> = [];

      for (const page of pages) {
        const pieces = chunkText(page.text, chunkSize, chunkOverlap);
        for (const piece of pieces) {
          chunks.push({
            page_number: page.pageNumber,
            chunk_index: chunkIndex,
            content: piece,
            token_count: Math.ceil(piece.length / 4),
          });
          chunkIndex += 1;
        }
      }

      res.status(200).json({
        original_filename: file.originalname,
        file_type: fileType,
        mime_type: file.mimetype || 'application/octet-stream',
        file_size: file.size,
        total_pages: pages.length,
        chunks,
      });
    } catch (err) {
      console.error('Document extraction error:', err);
      return sendCaughtError(
        res,
        err,
        500,
        'EXTRACTION_FAILED',
        'Failed to extract document contents.'
      );
    }
  });

  // Fast stateless file analysis (guest mode or direct file upload analysis)
  api.post('/quick-analyze', upload.array('files', 6), async (req, res) => {
    try {
      const uploadedFiles = (req.files as Express.Multer.File[] | undefined) || [];
      let extractedDocs: Array<{
        filename: string;
        totalPages: number;
        pages: Array<{ pageNumber: number; text: string }>;
      }> = [];

      if (uploadedFiles.length > 0) {
        extractedDocs = await Promise.all(
          uploadedFiles.map(async (file) => {
            const fileType = getFileExtensionType(file.originalname);
            if (!ALLOWED_EXTENSIONS.has(fileType)) {
              throw new Error(
                `Unsupported file format "${file.originalname}". Supported: PDF, DOCX, TXT, PNG, JPG, JPEG.`
              );
            }
            const pages = await extractDocumentPages({
              buffer: file.buffer,
              fileType,
              mimeType: file.mimetype || 'application/octet-stream',
              filename: file.originalname,
            });
            return {
              filename: file.originalname,
              totalPages: pages.length,
              pages,
            };
          })
        );
      } else if (req.body?.extracted_docs) {
        const rawDocs =
          typeof req.body.extracted_docs === 'string'
            ? JSON.parse(req.body.extracted_docs)
            : req.body.extracted_docs;
        if (Array.isArray(rawDocs)) {
          extractedDocs = rawDocs;
        }
      }

      if (!extractedDocs.length) {
        return sendApiError(res, 400, 'NO_FILES', 'Please attach at least one file to analyze.');
      }

      for (const doc of extractedDocs) {
        const docPageCount = Number(doc.totalPages || doc.pages?.length || 0);
        if (docPageCount > MAX_DOCUMENT_PAGES) {
          return sendApiError(
            res,
            400,
            'PAGE_LIMIT_EXCEEDED',
            `Documents are limited to a maximum of ${MAX_DOCUMENT_PAGES} pages. "${doc.filename}" has ${docPageCount} pages.`
          );
        }
      }

      const mode = String(req.body?.mode || 'overview');
      const researchMode = String(req.body?.research_mode || 'comparison');
      const learningDepth = String(req.body?.learning_depth || 'beginner');
      const selectedTool = String(req.body?.selected_tool || 'brief-description');
      const forceRefresh = req.body?.force_refresh === true || req.body?.force_refresh === 'true';
      const question = String(
        req.body?.question ||
          req.body?.prompt ||
          `Analyze ${extractedDocs.map((d) => d.filename).join(', ')} and extract key content.`
      ).trim();

      const allChunks: Array<{
        id: number;
        documentId: string;
        filename: string;
        pageNumber: number;
        chunkIndex: number;
        content: string;
      }> = [];
      let chunkIdCounter = 1;
      extractedDocs.forEach((doc, docIdx) => {
        const pageList = doc.pages || [];
        const chunkSize = pageList.length > 120 ? 2200 : 1100;
        const chunkOverlap = pageList.length > 120 ? 220 : 180;
        let idxInDoc = 0;
        for (const page of pageList) {
          const pieces = chunkText(page.text || '', chunkSize, chunkOverlap);
          for (const piece of pieces) {
            allChunks.push({
              id: chunkIdCounter,
              documentId: `quick-${docIdx}`,
              filename: doc.filename,
              pageNumber: page.pageNumber || 1,
              chunkIndex: idxInDoc,
              content: piece,
            });
            chunkIdCounter += 1;
            idxInDoc += 1;
          }
        }
      });

      const docSummaries = extractedDocs.map((d) => ({
        originalFilename: d.filename,
        totalPages: d.totalPages || (d.pages ? d.pages.length : 1),
      }));
      const fullChunksWithScore: RetrievedChunk[] = allChunks.map((c) => ({ ...c, score: 1 }));

      let result: unknown;
      if (mode === 'bundle') {
        result = await synthesizeDocumentBundleFromChunks({
          docs: docSummaries,
          chunks: fullChunksWithScore,
          learningDepth,
          focusQuery: question,
          forceRefresh,
        });
      } else if (mode === 'skimming') {
        result = await synthesizeTopicSkimmingFromChunks({
          docs: docSummaries,
          chunks: fullChunksWithScore,
          learningDepth,
          focusQuery: question,
          forceRefresh,
        });
      } else if (mode === 'graph') {
        const rawCodeAnalysis =
          typeof req.body?.code_analysis === 'string'
            ? JSON.parse(req.body.code_analysis)
            : req.body?.code_analysis;
        const { positionedNodes, validEdges, code_analysis } = await synthesizeKnowledgeGraphFromChunks({
          chunks: fullChunksWithScore,
          focusQuery: question,
          forceRefresh,
          codeAnalysis: rawCodeAnalysis || undefined,
        });
        result = {
          session_id: 'quick-session',
          problem_statement: code_analysis?.problem_statement || '',
          code_analysis,
          nodes: positionedNodes.map((n) => ({
            id: n.key,
            step_order: n.step_order,
            label: n.label,
            category: n.category,
            type_label: n.type_label,
            operation_verb: n.operation_verb,
            data_structure: n.data_structure,
            state_transition: n.state_transition,
            summary: n.summary,
            pages: n.pages,
            map_version: n.map_version,
            problem_statement: n.problem_statement,
            x: n.x,
            y: n.y,
            z: n.z,
          })),
          edges: validEdges.map((e) => ({
            source: e.source_key,
            target: e.target_key,
            relation: e.relation,
            label: e.label,
            is_roadmap: e.is_roadmap,
          })),
        };
      } else if (mode === 'journey') {
        result = await synthesizeLearningJourneyFromChunks({
          chunks: sampleFullDocumentCoverage(allChunks, 24000),
          learningDepth,
        });
      } else if (mode === 'insights') {
        result = await synthesizeResearchAnalysisFromChunks({
          docs: docSummaries,
          chunks: sampleFullDocumentCoverage(allChunks, 24000),
          mode: researchMode,
          focusQuery: question,
        });
      } else if (mode === 'decision') {
        result = await synthesizeDecisionReportFromChunks({
          retrieved: rankChunksFast(allChunks, question, 8),
          decisionQuestion: question,
        });
      } else {
        result = await synthesizeOverviewFromChunks({
          question,
          retrieved: rankChunksFast(allChunks, question, 8),
          learningDepth,
          selectedTool,
        });
      }

      res.json({
        mode,
        extracted_docs: uploadedFiles.length > 0 ? extractedDocs : undefined,
        result,
      });
    } catch (err: unknown) {
      console.error('Quick analyze error:', err);
      return sendCaughtError(
        res,
        err,
        400,
        'QUICK_ANALYZE_FAILED',
        'Unable to analyze uploaded file.'
      );
    }
  });

  // Authenticated AI Synthesis Endpoints (stateless: chunks come from client's Firestore)
  api.post('/search/ask', requireAuth, async (req, res) => {
    try {
      const question = String(req.body?.question || '').trim();
      if (!question) {
        return sendApiError(res, 400, 'VALIDATION_ERROR', 'Question is required.');
      }
      const chunks = normalizeClientChunks(req.body?.chunks);
      const ranked = rankChunksFast(chunks, question, 8);
      const result = await synthesizeOverviewFromChunks({
        question,
        retrieved: ranked,
        historyText: String(req.body?.history_text || ''),
        learningDepth: String(req.body?.learning_depth || 'beginner'),
        selectedTool: String(req.body?.selected_tool || 'brief-description'),
      });
      res.json(result);
    } catch (err: unknown) {
      console.error('Search ask error:', err);
      return sendCaughtError(res, err, 400, 'RAG_FAILED', 'Unable to answer question.');
    }
  });

  api.post('/analysis/bundle', requireAuth, async (req, res) => {
    try {
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const docs = normalizeClientDocs(req.body?.docs, chunks);
      const result = await synthesizeDocumentBundleFromChunks({
        docs,
        chunks,
        learningDepth: String(req.body?.learning_depth || 'beginner'),
        focusQuery: String(req.body?.question || ''),
        forceRefresh: Boolean(req.body?.force_refresh),
      });
      res.json(result);
    } catch (err: unknown) {
      console.error('Bundle analysis error:', err);
      return sendCaughtError(res, err, 400, 'BUNDLE_FAILED', 'Document analysis failed.');
    }
  });

  api.post('/analysis/topic-skimming', requireAuth, async (req, res) => {
    try {
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const docs = normalizeClientDocs(req.body?.docs, chunks);
      const result = await synthesizeTopicSkimmingFromChunks({
        docs,
        chunks,
        learningDepth: String(req.body?.learning_depth || 'beginner'),
        focusQuery: String(req.body?.question || ''),
        forceRefresh: Boolean(req.body?.force_refresh),
      });
      res.json(result);
    } catch (err: unknown) {
      console.error('Topic skimming error:', err);
      return sendCaughtError(res, err, 400, 'SKIMMING_FAILED', 'Topic skimming failed.');
    }
  });

  api.post('/analysis/knowledge-graph', requireAuth, async (req, res) => {
    try {
      const sessionId = String(req.body?.session_id || 'session').trim();
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const { positionedNodes, validEdges, code_analysis } = await synthesizeKnowledgeGraphFromChunks({
        chunks,
        focusQuery: String(req.body?.question || ''),
        forceRefresh: Boolean(req.body?.force_refresh),
        codeAnalysis: req.body?.code_analysis || undefined,
      });
      res.json({
        session_id: sessionId,
        problem_statement: code_analysis?.problem_statement || '',
        code_analysis,
        nodes: positionedNodes.map((n) => ({
          id: n.key,
          step_order: n.step_order,
          label: n.label,
          category: n.category,
          type_label: n.type_label,
          operation_verb: n.operation_verb,
          data_structure: n.data_structure,
          state_transition: n.state_transition,
          summary: n.summary,
          pages: n.pages,
          map_version: n.map_version,
          problem_statement: n.problem_statement,
          x: n.x,
          y: n.y,
          z: n.z,
        })),
        edges: validEdges.map((e) => ({
          source: e.source_key,
          target: e.target_key,
          relation: e.relation,
          label: e.label,
          is_roadmap: e.is_roadmap,
        })),
      });
    } catch (err: unknown) {
      console.error('Knowledge graph generation error:', err);
      return sendCaughtError(
        res,
        err,
        400,
        'GRAPH_FAILED',
        'Knowledge graph generation failed.'
      );
    }
  });

  api.post('/analysis/learning-journey', requireAuth, async (req, res) => {
    try {
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const result = await synthesizeLearningJourneyFromChunks({
        chunks,
        learningDepth: String(req.body?.learning_depth || 'beginner'),
      });
      res.json(result);
    } catch (err: unknown) {
      console.error('Learning journey error:', err);
      return sendCaughtError(
        res,
        err,
        400,
        'JOURNEY_FAILED',
        'Learning journey generation failed.'
      );
    }
  });

  for (const [route, mode] of [
    ['/analysis/research-comparison', 'comparison'],
    ['/analysis/research-gaps', 'gaps'],
    ['/analysis/contradictions', 'contradictions'],
    ['/analysis/evidence', 'evidence'],
  ] as const) {
    api.post(route, requireAuth, async (req, res) => {
      try {
        const chunks = normalizeClientChunks(req.body?.chunks);
        if (!chunks.length) {
          return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
        }
        const docs = normalizeClientDocs(req.body?.docs, chunks);
        const result = await synthesizeResearchAnalysisFromChunks({
          docs,
          chunks,
          mode,
          focusQuery: req.body?.focus_query ? String(req.body.focus_query) : null,
        });
        res.json(result);
      } catch (err: unknown) {
        console.error(`Research analysis (${mode}) error:`, err);
        return sendCaughtError(res, err, 400, 'RESEARCH_FAILED', 'Research analysis failed.');
      }
    });
  }

  api.post('/analysis/decision-report', requireAuth, async (req, res) => {
    try {
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const decisionQuestion = String(
        req.body?.decision_question || 'Evaluate key architectural and research trade-offs.'
      ).trim();
      const ranked = rankChunksFast(chunks, decisionQuestion, 14);
      const result = await synthesizeDecisionReportFromChunks({
        retrieved: ranked,
        decisionQuestion,
      });
      res.json(result);
    } catch (err: unknown) {
      console.error('Decision report error:', err);
      return sendCaughtError(res, err, 400, 'DECISION_FAILED', 'Decision report failed.');
    }
  });

  api.post('/learning/generate-quiz', requireAuth, async (req, res) => {
    try {
      const chunks = normalizeClientChunks(req.body?.chunks);
      if (!chunks.length) {
        return sendApiError(res, 400, 'NO_DOCS', 'Please upload at least one document first.');
      }
      const quiz = await synthesizeQuizFromChunks({
        chunks,
        difficulty: String(req.body?.difficulty || 'beginner'),
        numQuestions: Number(req.body?.num_questions || 5),
      });
      res.json(quiz);
    } catch (err: unknown) {
      console.error('Generate quiz error:', err);
      return sendCaughtError(res, err, 400, 'QUIZ_GEN_FAILED', 'Quiz generation failed.');
    }
  });

  app.use('/api/v1', api);

  // Vite dev middleware or static dist serving
  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');
  if (isProd && fs.existsSync(distDir)) {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  const port = 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`KNOWFLOW AI server running on http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
