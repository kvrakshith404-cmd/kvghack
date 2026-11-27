import {
  getSessionGraph,
  getSessionSummary as getFirestoreSessionSummary,
  listSessionMessages,
  loadChunksForDocuments,
  saveSessionGraph,
  saveSessionMessageExchange,
  saveSessionSummary,
} from '../lib/firestoreService.ts';
import { apiRequest } from './api.js';

export async function askQuestion({
  question,
  documentIds = [],
  sessionId = null,
  learningDepth = 'beginner',
  selectedTool = 'brief-description',
}) {
  const { chunks } = await loadChunksForDocuments(documentIds);
  let historyText = '';
  if (sessionId) {
    const prevMsgs = await listSessionMessages(sessionId).catch(() => []);
    if (prevMsgs.length > 0) {
      historyText = prevMsgs
        .slice(-6)
        .map((m) => `${String(m.role || 'user').toUpperCase()}: ${String(m.content || '').slice(0, 500)}`)
        .join('\n');
    }
  }

  const result = await apiRequest('/search/ask', {
    method: 'POST',
    body: {
      question,
      chunks,
      history_text: historyText,
      learning_depth: learningDepth,
      selected_tool: selectedTool,
    },
  });

  if (sessionId) {
    await saveSessionMessageExchange(sessionId, question, result);
  }
  return result;
}

export async function runDocumentBundle({
  documentIds,
  sessionId = null,
  question = '',
  learningDepth = 'beginner',
  forceRefresh = false,
}) {
  const { docs, chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload and complete processing for at least one document first.');
  }
  const bundle = await apiRequest('/analysis/bundle', {
    method: 'POST',
    body: {
      docs,
      chunks,
      question,
      learning_depth: learningDepth,
      force_refresh: Boolean(forceRefresh),
    },
  });

  if (sessionId) {
    await Promise.all([
      bundle?.skimming ? saveSessionSummary(sessionId, bundle.skimming) : Promise.resolve(),
      bundle?.graph ? saveSessionGraph(sessionId, { nodes: bundle.graph.nodes, edges: bundle.graph.edges }) : Promise.resolve(),
    ]);
  }
  return bundle;
}

export async function runTopicSkimming({
  documentIds,
  sessionId = null,
  question = '',
  learningDepth = 'beginner',
  forceRefresh = false,
}) {
  const { docs, chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload at least one document first.');
  }
  const result = await apiRequest('/analysis/topic-skimming', {
    method: 'POST',
    body: {
      docs,
      chunks,
      question,
      learning_depth: learningDepth,
      force_refresh: Boolean(forceRefresh),
    },
  });
  if (sessionId && result) {
    await saveSessionSummary(sessionId, result);
  }
  return result;
}

export async function generateKnowledgeGraph({
  documentIds,
  sessionId,
  question = '',
  codeAnalysis = null,
  forceRefresh = false,
}) {
  const { chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload at least one document first.');
  }
  const graph = await apiRequest('/analysis/knowledge-graph', {
    method: 'POST',
    body: {
      chunks,
      session_id: sessionId || 'session',
      question,
      code_analysis: codeAnalysis,
      force_refresh: Boolean(forceRefresh),
    },
  });
  if (sessionId && graph) {
    await saveSessionGraph(sessionId, { nodes: graph.nodes, edges: graph.edges });
  }
  return graph;
}

export async function getKnowledgeGraph(sessionId) {
  return getSessionGraph(sessionId);
}

export async function getSessionSummary(sessionId) {
  return getFirestoreSessionSummary(sessionId);
}

export async function generateLearningJourney({ documentIds, learningDepth = 'beginner' }) {
  const { chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload at least one document first.');
  }
  return apiRequest('/analysis/learning-journey', {
    method: 'POST',
    body: {
      chunks,
      learning_depth: learningDepth,
    },
  });
}

export async function runResearchAnalysis(mode, { documentIds, focusQuery = null }) {
  const endpointMap = {
    comparison: '/analysis/research-comparison',
    gaps: '/analysis/research-gaps',
    contradictions: '/analysis/contradictions',
    evidence: '/analysis/evidence',
  };
  const endpoint = endpointMap[mode] || endpointMap.comparison;
  const { docs, chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload at least one document first.');
  }
  return apiRequest(endpoint, {
    method: 'POST',
    body: {
      docs,
      chunks,
      focus_query: focusQuery,
    },
  });
}

export async function generateDecisionReport({ documentIds, decisionQuestion }) {
  const { chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload at least one document first.');
  }
  return apiRequest('/analysis/decision-report', {
    method: 'POST',
    body: {
      chunks,
      decision_question: decisionQuestion,
    },
  });
}

export async function quickAnalyze({
  files = [],
  extractedDocs = null,
  question = '',
  mode = 'overview',
  researchMode = 'comparison',
  learningDepth = 'beginner',
  selectedTool = 'brief-description',
  codeAnalysis = null,
  forceRefresh = false,
}) {
  if (files && files.length > 0) {
    const formData = new FormData();
    files.forEach((f) => formData.append('files', f));
    formData.append('question', question);
    formData.append('mode', mode);
    formData.append('research_mode', researchMode);
    formData.append('learning_depth', learningDepth);
    formData.append('selected_tool', selectedTool);
    if (codeAnalysis) {
      formData.append('code_analysis', JSON.stringify(codeAnalysis));
    }
    formData.append('force_refresh', String(Boolean(forceRefresh)));
    return apiRequest('/quick-analyze', {
      method: 'POST',
      skipAuth: true,
      body: formData,
    });
  }

  return apiRequest('/quick-analyze', {
    method: 'POST',
    skipAuth: true,
    body: {
      extracted_docs: extractedDocs || [],
      question,
      mode,
      research_mode: researchMode,
      learning_depth: learningDepth,
      selected_tool: selectedTool,
      code_analysis: codeAnalysis,
      force_refresh: Boolean(forceRefresh),
    },
  });
}
