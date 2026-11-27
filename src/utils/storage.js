/**
 * LocalStorage persistence layer for KNOWFLOW AI frontend demo state.
 * Designed so a future backend API adapter can replace these methods cleanly.
 */

const STORAGE_KEY = 'knowflow_ai_state_v1';
const QUICK_DOCS_SESSION_KEY = 'knowflow_quick_docs_v1';

function pruneLiveOutputsMap(rawMap) {
  if (!rawMap || typeof rawMap !== 'object') return {};
  const entries = Object.entries(rawMap).slice(-10);
  return Object.fromEntries(entries);
}

export function loadQuickDocsCache() {
  try {
    const raw = window.sessionStorage.getItem(QUICK_DOCS_SESSION_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

export function saveQuickDocsCache(quickDocsBySession) {
  try {
    if (!quickDocsBySession || typeof quickDocsBySession !== 'object') return;
    const entries = Object.entries(quickDocsBySession).slice(-4);
    window.sessionStorage.setItem(QUICK_DOCS_SESSION_KEY, JSON.stringify(Object.fromEntries(entries)));
  } catch {
    // Gracefully skip if sessionStorage quota is exceeded by very large 500-page PDFs
    try {
      window.sessionStorage.removeItem(QUICK_DOCS_SESSION_KEY);
    } catch {
      // Ignore
    }
  }
}

export function loadPersistedState(defaults) {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return {
        ...structuredClone(defaults),
        liveOutputsBySession: {},
      };
    }
    const parsed = JSON.parse(raw);
    return {
      ...structuredClone(defaults),
      ...parsed,
      liveOutputsBySession: pruneLiveOutputsMap(parsed.liveOutputsBySession),
      preferences: {
        ...defaults.preferences,
        ...(parsed.preferences || {}),
      },
      quizState: {
        ...defaults.quizState,
        ...(parsed.quizState || {}),
      },
    };
  } catch (err) {
    console.warn('Unable to read persisted demo state:', err);
    return {
      ...structuredClone(defaults),
      liveOutputsBySession: {},
    };
  }
}

export function savePersistedState(state) {
  try {
    // Strip transient non-serializable fields (like File objects or blob URLs)
    const cleanDocs = (state.documents || []).map((doc) => ({
      id: doc.id,
      name: doc.name,
      type: doc.type,
      size: doc.size,
      uploadedAt: doc.uploadedAt,
      status: doc.status,
      isDemo: Boolean(doc.isDemo),
      previewText: doc.previewText || '',
      summaryNote: doc.summaryNote || '',
      pages: doc.pages || null,
    }));

    const payload = {
      theme: state.theme,
      sidebarCollapsed: state.sidebarCollapsed,
      toolsPanelCollapsed: state.toolsPanelCollapsed,
      learningDepth: state.learningDepth,
      selectedToolId: state.selectedToolId,
      sessions: state.sessions,
      activeSessionId: state.activeSessionId,
      documents: cleanDocs,
      savedKnowledge: state.savedKnowledge,
      completedJourneySteps: state.completedJourneySteps,
      cognitiveEffortRating: state.cognitiveEffortRating,
      quizState: state.quizState,
      learningHistory: state.learningHistory,
      preferences: state.preferences,
      liveOutputsBySession: pruneLiveOutputsMap(state.liveOutputsBySession),
    };

    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch (err) {
    console.warn('Unable to save demo state to LocalStorage:', err);
  }
}

export function clearPersistedState() {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
    window.sessionStorage.removeItem(QUICK_DOCS_SESSION_KEY);
  } catch (err) {
    console.warn('Unable to clear LocalStorage:', err);
  }
}
