import {
  deleteKnowledgeItem,
  getLearningProgressSummary,
  listKnowledgeItems,
  loadChunksForDocuments,
  saveEffortFeedbackEvent,
  saveGeneratedQuiz,
  saveKnowledgeItem,
  submitQuizAttempt,
} from '../lib/firestoreService.ts';
import { apiRequest } from './api.js';

export async function generateQuiz({ documentIds, sessionId = null, difficulty = 'beginner', numQuestions = 5 }) {
  const { chunks } = await loadChunksForDocuments(documentIds);
  if (!chunks.length) {
    throw new Error('Upload and complete processing for at least one document before generating a quiz.');
  }
  const generated = await apiRequest('/learning/generate-quiz', {
    method: 'POST',
    body: {
      chunks,
      difficulty,
      num_questions: numQuestions,
    },
  });
  return saveGeneratedQuiz({
    sessionId,
    title: generated.title,
    difficulty: generated.difficulty,
    questions: generated.questions,
  });
}

export async function submitQuiz({ quizId, answers }) {
  return submitQuizAttempt(quizId, answers);
}

export async function getLearningProgress() {
  return getLearningProgressSummary();
}

export async function saveKnowledge({ title, content, category = 'Learning Notes', sourceReference = '' }) {
  return saveKnowledgeItem({
    title,
    content,
    category,
    sourceReference,
  });
}

export async function listSavedKnowledge() {
  return listKnowledgeItems();
}

export async function deleteSavedKnowledge(itemId) {
  return deleteKnowledgeItem(itemId);
}

export async function submitEffortFeedback({ sessionId = null, selfReportedEffort, feedback = '' }) {
  return saveEffortFeedbackEvent({
    sessionId,
    selfReportedEffort,
    feedback,
  });
}
