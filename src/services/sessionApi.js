import {
  createUserSession,
  deleteUserSession,
  listSessionMessages as listFirestoreSessionMessages,
  listUserSessions,
  updateUserSession,
} from '../lib/firestoreService.ts';

export async function createSession({
  title,
  prompt = '',
  learningDepth = 'beginner',
  selectedTool = 'topic-skimming',
  activeTab = 'skimming',
  attachments = [],
  attachedDocIds = [],
}) {
  return createUserSession({
    title,
    prompt,
    learningDepth,
    selectedTool,
    activeTab,
    attachments,
    attachedDocIds,
  });
}

export async function listSessions() {
  return listUserSessions();
}

export async function updateSession(sessionId, payload) {
  return updateUserSession(sessionId, payload);
}

export async function deleteSession(sessionId) {
  return deleteUserSession(sessionId);
}

export async function listSessionMessages(sessionId) {
  return listFirestoreSessionMessages(sessionId);
}
