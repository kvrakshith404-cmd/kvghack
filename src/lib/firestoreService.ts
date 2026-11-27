import {
  collection,
  deleteDoc,
  doc,
  getDoc,
  getDocs,
  limit,
  orderBy,
  query,
  serverTimestamp,
  setDoc,
  Timestamp,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import { auth, db, handleFirestoreError, OperationType } from './firebase.ts';

function requireUid(): string {
  const uid = auth.currentUser?.uid;
  if (!uid) {
    throw new Error('Authentication required to access workspace data.');
  }
  return uid;
}

function clampStr(val: unknown, maxLen: number, fallback = ''): string {
  const s = typeof val === 'string' ? val.trim() : val == null ? fallback : String(val).trim();
  return s.slice(0, maxLen);
}

function clampNonEmpty(val: unknown, maxLen: number, fallback: string): string {
  const s = clampStr(val, maxLen);
  return s.length > 0 ? s : fallback.slice(0, maxLen);
}

function clampStringList(arr: unknown, maxItems: number, maxItemLen = 300): string[] {
  if (!Array.isArray(arr)) return [];
  return arr
    .slice(0, maxItems)
    .map((item) => clampStr(item, maxItemLen))
    .filter((s) => s.length > 0);
}

function toIso(ts: unknown): string {
  if (ts instanceof Timestamp) return ts.toDate().toISOString();
  if (ts && typeof (ts as { toDate?: () => Date }).toDate === 'function') {
    return (ts as { toDate: () => Date }).toDate().toISOString();
  }
  if (typeof ts === 'string' && ts) return ts;
  return new Date().toISOString();
}

// -----------------------------------------------------------------------------
// User Profile (/users/{userId})
// -----------------------------------------------------------------------------
export async function syncUserProfile(firebaseUser: {
  uid: string;
  email?: string | null;
  displayName?: string | null;
}) {
  const userId = firebaseUser.uid;
  const path = `users/${userId}`;
  const ref = doc(db, 'users', userId);
  const safeEmail = clampStr(firebaseUser.email || `${userId}@users.knowflow.local`, 254);
  const resolvedName = clampNonEmpty(
    firebaseUser.displayName || safeEmail.split('@')[0],
    120,
    'Researcher'
  );

  try {
    const snap = await getDoc(ref);
    if (!snap.exists()) {
      await setDoc(ref, {
        uid: userId,
        email: safeEmail,
        fullName: resolvedName,
        role: 'researcher',
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
      return {
        id: userId,
        email: safeEmail,
        full_name: resolvedName,
        role: 'researcher',
      };
    }

    const data = snap.data();
    if (data.email !== safeEmail) {
      await updateDoc(ref, {
        email: safeEmail,
        updatedAt: serverTimestamp(),
      });
    }

    return {
      id: userId,
      email: safeEmail,
      full_name: clampNonEmpty(data.fullName, 120, resolvedName),
      role: String(data.role || 'researcher'),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, path);
  }
}

export async function getUserProfile() {
  const userId = requireUid();
  const path = `users/${userId}`;
  try {
    const snap = await getDoc(doc(db, 'users', userId));
    if (!snap.exists()) {
      const u = auth.currentUser!;
      return syncUserProfile(u);
    }
    const data = snap.data();
    return {
      id: userId,
      email: String(data.email || ''),
      full_name: String(data.fullName || 'Researcher'),
      role: String(data.role || 'researcher'),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, path);
  }
}

export async function updateUserProfileName(fullName: string) {
  const userId = requireUid();
  const path = `users/${userId}`;
  const cleanName = clampNonEmpty(fullName, 120, 'Researcher');
  try {
    const ref = doc(db, 'users', userId);
    await updateDoc(ref, {
      fullName: cleanName,
      updatedAt: serverTimestamp(),
    });
    const snap = await getDoc(ref);
    const data = snap.data() || {};
    return {
      id: userId,
      email: String(data.email || ''),
      full_name: cleanName,
      role: String(data.role || 'researcher'),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

// -----------------------------------------------------------------------------
// Documents & Chunks (/users/{userId}/documents/{docId}/chunks/{chunkId})
// -----------------------------------------------------------------------------
export interface ExtractedDocumentResult {
  original_filename: string;
  file_type: string;
  mime_type: string;
  file_size: number;
  total_pages: number;
  chunks: Array<{
    page_number: number;
    chunk_index: number;
    content: string;
    token_count: number;
  }>;
}

const extractedChunksCache = new Map<
  string,
  Array<{ pageNumber: number; chunkIndex: number; content: string }>
>();

export async function saveExtractedDocument(extracted: ExtractedDocumentResult) {
  const userId = requireUid();
  const docsCol = collection(db, 'users', userId, 'documents');
  const docRef = doc(docsCol);
  const docId = docRef.id;
  const docPath = `users/${userId}/documents/${docId}`;

  const filename = clampNonEmpty(extracted.original_filename, 260, 'document.txt');
  const fileType = clampNonEmpty(extracted.file_type, 16, 'TXT');
  const mimeType = clampNonEmpty(extracted.mime_type, 128, 'text/plain');
  const fileSize = Math.max(0, Math.min(52428800, Math.round(Number(extracted.file_size || 0))));
  const totalPages = Math.max(0, Math.min(500, Math.round(Number(extracted.total_pages || 0))));

  const rawChunks = (extracted.chunks || []).slice(0, 2500);
  const sanitizedChunks = rawChunks.map((chunk, idx) => ({
    pageNumber: Math.max(1, Math.min(500, Math.round(Number(chunk.page_number || 1)))),
    chunkIndex: Math.max(0, Math.min(10000, Math.round(Number(chunk.chunk_index ?? idx)))),
    content: clampNonEmpty(chunk.content, 6000, ' '),
    tokenCount: Math.max(0, Math.min(3000, Math.round(Number(chunk.token_count || 0)))),
  }));

  try {
    // Commit parent doc + first batch of chunks atomically (respecting 500-op Firestore batch limit)
    const FIRST_BATCH_CHUNKS = 400;
    const firstBatch = writeBatch(db);
    firstBatch.set(docRef, {
      userId,
      originalFilename: filename,
      fileType,
      mimeType,
      fileSize,
      processingStatus: 'completed',
      processingError: '',
      extractedTextStatus: 'completed',
      totalPages,
      uploadedAt: serverTimestamp(),
    });

    const chunksCol = collection(db, 'users', userId, 'documents', docId, 'chunks');
    for (const chunk of sanitizedChunks.slice(0, FIRST_BATCH_CHUNKS)) {
      const chunkRef = doc(chunksCol);
      firstBatch.set(chunkRef, {
        userId,
        documentId: docId,
        pageNumber: chunk.pageNumber,
        chunkIndex: chunk.chunkIndex,
        content: chunk.content,
        tokenCount: chunk.tokenCount,
        createdAt: serverTimestamp(),
      });
    }
    await firstBatch.commit();

    const remainingCommits: Promise<void>[] = [];
    for (let i = FIRST_BATCH_CHUNKS; i < sanitizedChunks.length; i += 400) {
      const batch = writeBatch(db);
      for (const chunk of sanitizedChunks.slice(i, i + 400)) {
        const chunkRef = doc(chunksCol);
        batch.set(chunkRef, {
          userId,
          documentId: docId,
          pageNumber: chunk.pageNumber,
          chunkIndex: chunk.chunkIndex,
          content: chunk.content,
          tokenCount: chunk.tokenCount,
          createdAt: serverTimestamp(),
        });
      }
      remainingCommits.push(batch.commit());
    }
    if (remainingCommits.length > 0) {
      await Promise.all(remainingCommits);
    }

    if (extractedChunksCache.size > 20) {
      const oldestKey = extractedChunksCache.keys().next().value;
      if (oldestKey) extractedChunksCache.delete(oldestKey);
    }
    extractedChunksCache.set(
      docId,
      sanitizedChunks.map((c) => ({
        pageNumber: c.pageNumber,
        chunkIndex: c.chunkIndex,
        content: c.content,
      }))
    );

    return {
      id: docId,
      original_filename: filename,
      file_type: fileType,
      file_size: fileSize,
      uploaded_at: new Date().toISOString(),
      processing_status: 'completed',
      processing_error: '',
      extracted_text_status: 'completed',
      total_pages: totalPages,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, docPath);
  }
}

export async function listUserDocuments() {
  const userId = requireUid();
  const path = `users/${userId}/documents`;
  try {
    const q = query(
      collection(db, 'users', userId, 'documents'),
      where('userId', '==', userId),
      orderBy('uploadedAt', 'desc'),
      limit(100)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        original_filename: String(data.originalFilename || 'Document'),
        file_type: String(data.fileType || 'TXT'),
        file_size: Number(data.fileSize || 0),
        uploaded_at: toIso(data.uploadedAt),
        processing_status: String(data.processingStatus || 'completed'),
        processing_error: String(data.processingError || ''),
        extracted_text_status: String(data.extractedTextStatus || 'completed'),
        total_pages: Number(data.totalPages || 0),
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function getUserDocumentStatus(documentId: string) {
  const userId = requireUid();
  const path = `users/${userId}/documents/${documentId}`;
  try {
    const snap = await getDoc(doc(db, 'users', userId, 'documents', documentId));
    if (!snap.exists()) throw new Error('Document not found.');
    const data = snap.data();
    return {
      id: snap.id,
      processing_status: String(data.processingStatus || 'completed'),
      processing_error: String(data.processingError || ''),
      extracted_text_status: String(data.extractedTextStatus || 'completed'),
      total_pages: Number(data.totalPages || 0),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, path);
  }
}

export async function getUserDocumentContent(documentId: string) {
  const userId = requireUid();
  const docPath = `users/${userId}/documents/${documentId}`;
  const chunksPath = `${docPath}/chunks`;
  try {
    const docSnap = await getDoc(doc(db, 'users', userId, 'documents', documentId));
    if (!docSnap.exists()) throw new Error('Document not found.');
    const docData = docSnap.data();

    const q = query(
      collection(db, 'users', userId, 'documents', documentId, 'chunks'),
      where('userId', '==', userId),
      orderBy('chunkIndex', 'asc')
    );
    const chunkSnaps = await getDocs(q);

    const pageMap = new Map<number, string[]>();
    for (const c of chunkSnaps.docs) {
      const cd = c.data();
      const pageNum = Number(cd.pageNumber || 1);
      const list = pageMap.get(pageNum) || [];
      list.push(String(cd.content || ''));
      pageMap.set(pageNum, list);
    }

    const pages = Array.from(pageMap.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([pageNumber, texts]) => ({
        page_number: pageNumber,
        extracted_text: texts.join('\n\n'),
      }));

    return {
      id: docSnap.id,
      original_filename: String(docData.originalFilename || 'Document'),
      total_pages: Number(docData.totalPages || pages.length),
      pages,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, chunksPath);
  }
}

export async function loadChunksForDocuments(documentIds: string[] = []) {
  const userId = requireUid();
  const docs = await listUserDocuments();
  const completedDocs = docs.filter((d) => d.processing_status === 'completed');
  const targetDocs =
    documentIds.length > 0
      ? completedDocs.filter((d) => documentIds.includes(d.id))
      : completedDocs;

  if (targetDocs.length === 0) {
    return { docs: [], chunks: [] };
  }

  const allChunks: Array<{
    id: number;
    documentId: string;
    filename: string;
    pageNumber: number;
    chunkIndex: number;
    content: string;
  }> = [];

  let counter = 1;
  await Promise.all(
    targetDocs.map(async (d) => {
      const cached = extractedChunksCache.get(d.id);
      if (cached && cached.length > 0) {
        for (const c of cached) {
          allChunks.push({
            id: counter++,
            documentId: d.id,
            filename: d.original_filename,
            pageNumber: c.pageNumber,
            chunkIndex: c.chunkIndex,
            content: c.content,
          });
        }
        return;
      }

      const chunksPath = `users/${userId}/documents/${d.id}/chunks`;
      try {
        const q = query(
          collection(db, 'users', userId, 'documents', d.id, 'chunks'),
          where('userId', '==', userId),
          orderBy('chunkIndex', 'asc')
        );
        const snap = await getDocs(q);
        const loadedForDoc: Array<{ pageNumber: number; chunkIndex: number; content: string }> = [];
        for (const c of snap.docs) {
          const cd = c.data();
          const entry = {
            pageNumber: Number(cd.pageNumber || 1),
            chunkIndex: Number(cd.chunkIndex || 0),
            content: String(cd.content || ''),
          };
          loadedForDoc.push(entry);
          allChunks.push({
            id: counter++,
            documentId: d.id,
            filename: d.original_filename,
            pageNumber: entry.pageNumber,
            chunkIndex: entry.chunkIndex,
            content: entry.content,
          });
        }
        if (loadedForDoc.length > 0) {
          extractedChunksCache.set(d.id, loadedForDoc);
        }
      } catch (err) {
        handleFirestoreError(err, OperationType.LIST, chunksPath);
      }
    })
  );

  return {
    docs: targetDocs.map((d) => ({
      id: d.id,
      originalFilename: d.original_filename,
      totalPages: d.total_pages,
    })),
    chunks: allChunks,
  };
}

export async function deleteUserDocument(documentId: string) {
  const userId = requireUid();
  const docPath = `users/${userId}/documents/${documentId}`;
  extractedChunksCache.delete(documentId);
  try {
    const q = query(
      collection(db, 'users', userId, 'documents', documentId, 'chunks'),
      where('userId', '==', userId)
    );
    const chunkSnaps = await getDocs(q);
    const deletions: Promise<void>[] = [];
    for (let i = 0; i < chunkSnaps.docs.length; i += 400) {
      const batch = writeBatch(db);
      for (const c of chunkSnaps.docs.slice(i, i + 400)) {
        batch.delete(c.ref);
      }
      deletions.push(batch.commit());
    }
    if (deletions.length > 0) {
      await Promise.all(deletions);
    }
    await deleteDoc(doc(db, 'users', userId, 'documents', documentId));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, docPath);
  }
}

// -----------------------------------------------------------------------------
// Research Sessions & Artifacts
// -----------------------------------------------------------------------------
export async function createUserSession({
  title,
  prompt = '',
  learningDepth = 'beginner',
  selectedTool = 'topic-skimming',
  activeTab = 'skimming',
  attachments = [],
  attachedDocIds = [],
}: {
  title: string;
  prompt?: string;
  learningDepth?: string;
  selectedTool?: string;
  activeTab?: string;
  attachments?: string[];
  attachedDocIds?: string[];
}) {
  const userId = requireUid();
  const sessionsCol = collection(db, 'users', userId, 'sessions');
  const sessionRef = doc(sessionsCol);
  const sessionId = sessionRef.id;
  const path = `users/${userId}/sessions/${sessionId}`;

  const cleanTitle = clampNonEmpty(title, 200, 'Untitled Research Session');
  const cleanPrompt = clampStr(prompt, 4000);
  const depth = ['beginner', 'intermediate', 'deep'].includes(learningDepth)
    ? learningDepth
    : 'beginner';
  const tool = clampNonEmpty(selectedTool, 64, 'topic-skimming');
  const tab = ['skimming', 'graph', 'overview'].includes(activeTab) ? activeTab : 'skimming';
  const cleanAttachments = clampStringList(attachments, 20, 260);
  const cleanDocIds = clampStringList(attachedDocIds, 20, 128);

  try {
    const batch = writeBatch(db);
    batch.set(sessionRef, {
      userId,
      title: cleanTitle,
      prompt: cleanPrompt,
      learningDepth: depth,
      selectedTool: tool,
      activeTab: tab,
      attachments: cleanAttachments,
      attachedDocIds: cleanDocIds,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });

    const eventRef = doc(collection(db, 'users', userId, 'learningProgress'));
    batch.set(eventRef, {
      userId,
      sessionId,
      eventType: 'session',
      topic: cleanTitle,
      score: 0,
      selfReportedEffort: 0,
      feedback: '',
      createdAt: serverTimestamp(),
    });

    await batch.commit();
    const nowIso = new Date().toISOString();
    return {
      id: sessionId,
      title: cleanTitle,
      prompt: cleanPrompt,
      learning_depth: depth,
      selected_tool: tool,
      active_tab: tab,
      attachments: cleanAttachments,
      attached_doc_ids: cleanDocIds,
      created_at: nowIso,
      updated_at: nowIso,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function listUserSessions() {
  const userId = requireUid();
  const path = `users/${userId}/sessions`;
  try {
    const q = query(
      collection(db, 'users', userId, 'sessions'),
      where('userId', '==', userId),
      orderBy('updatedAt', 'desc'),
      limit(50)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        title: String(data.title || 'Untitled Research Session'),
        prompt: String(data.prompt || data.title || ''),
        learning_depth: String(data.learningDepth || 'beginner'),
        selected_tool: String(data.selectedTool || 'topic-skimming'),
        active_tab: String(data.activeTab || 'skimming'),
        attachments: Array.isArray(data.attachments) ? data.attachments : [],
        attached_doc_ids: Array.isArray(data.attachedDocIds) ? data.attachedDocIds : [],
        created_at: toIso(data.createdAt),
        updated_at: toIso(data.updatedAt),
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function updateUserSession(
  sessionId: string,
  payload: {
    title?: string;
    prompt?: string;
    learning_depth?: string;
    selected_tool?: string;
    active_tab?: string;
  }
) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}`;
  try {
    const updates: Record<string, unknown> = {
      updatedAt: serverTimestamp(),
    };
    if (payload.title !== undefined) updates.title = clampNonEmpty(payload.title, 200, 'Session');
    if (payload.prompt !== undefined) updates.prompt = clampStr(payload.prompt, 4000);
    if (
      payload.learning_depth &&
      ['beginner', 'intermediate', 'deep'].includes(payload.learning_depth)
    ) {
      updates.learningDepth = payload.learning_depth;
    }
    if (payload.selected_tool) {
      updates.selectedTool = clampNonEmpty(payload.selected_tool, 64, 'topic-skimming');
    }
    if (
      payload.active_tab &&
      ['skimming', 'graph', 'overview'].includes(payload.active_tab)
    ) {
      updates.activeTab = payload.active_tab;
    }

    await updateDoc(doc(db, 'users', userId, 'sessions', sessionId), updates);
    const snap = await getDoc(doc(db, 'users', userId, 'sessions', sessionId));
    const data = snap.data() || {};
    return {
      id: sessionId,
      title: String(data.title || ''),
      learning_depth: String(data.learningDepth || 'beginner'),
      selected_tool: String(data.selectedTool || 'topic-skimming'),
      created_at: toIso(data.createdAt),
      updated_at: toIso(data.updatedAt),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function deleteUserSession(sessionId: string) {
  const userId = requireUid();
  const sessionPath = `users/${userId}/sessions/${sessionId}`;
  try {
    for (const sub of ['messages', 'graphs', 'summaries']) {
      const q = query(
        collection(db, 'users', userId, 'sessions', sessionId, sub),
        where('userId', '==', userId)
      );
      const snaps = await getDocs(q);
      for (let i = 0; i < snaps.docs.length; i += 400) {
        const batch = writeBatch(db);
        for (const item of snaps.docs.slice(i, i + 400)) {
          batch.delete(item.ref);
        }
        await batch.commit();
      }
    }
    await deleteDoc(doc(db, 'users', userId, 'sessions', sessionId));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, sessionPath);
  }
}

export async function listSessionMessages(sessionId: string) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/messages`;
  try {
    const q = query(
      collection(db, 'users', userId, 'sessions', sessionId, 'messages'),
      where('userId', '==', userId),
      orderBy('createdAt', 'asc'),
      limit(50)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        session_id: sessionId,
        role: String(data.role || 'assistant'),
        content: String(data.content || ''),
        direct_evidence: Array.isArray(data.directEvidence) ? data.directEvidence : [],
        ai_interpretations: Array.isArray(data.aiInterpretations) ? data.aiInterpretations : [],
        evidence_coverage: String(data.evidenceCoverage || ''),
        sources: Array.isArray(data.sources) ? data.sources : [],
        created_at: toIso(data.createdAt),
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function saveSessionMessageExchange(
  sessionId: string,
  question: string,
  output: {
    answer: string;
    direct_evidence?: string[];
    ai_interpretations?: string[];
    evidence_coverage?: string;
    sources?: Array<Record<string, unknown>>;
  }
) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/messages`;
  try {
    const msgsCol = collection(db, 'users', userId, 'sessions', sessionId, 'messages');
    const batch = writeBatch(db);

    batch.set(doc(msgsCol), {
      userId,
      sessionId,
      role: 'user',
      content: clampNonEmpty(question, 30000, 'Question'),
      directEvidence: [],
      aiInterpretations: [],
      evidenceCoverage: '',
      sources: [],
      createdAt: serverTimestamp(),
    });

    batch.set(doc(msgsCol), {
      userId,
      sessionId,
      role: 'assistant',
      content: clampNonEmpty(output.answer, 30000, 'No answer generated.'),
      directEvidence: clampStringList(output.direct_evidence, 20, 1000),
      aiInterpretations: clampStringList(output.ai_interpretations, 20, 1000),
      evidenceCoverage: clampStr(output.evidence_coverage, 500),
      sources: Array.isArray(output.sources) ? output.sources.slice(0, 10) : [],
      createdAt: serverTimestamp(),
    });

    await batch.commit();
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function saveSessionGraph(
  sessionId: string,
  graph: { nodes: Array<Record<string, unknown>>; edges: Array<Record<string, unknown>> }
) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/graphs/current`;
  const ref = doc(db, 'users', userId, 'sessions', sessionId, 'graphs', 'current');
  const nodes = Array.isArray(graph.nodes) ? graph.nodes.slice(0, 30) : [];
  const edges = Array.isArray(graph.edges) ? graph.edges.slice(0, 60) : [];

  try {
    const existing = await getDoc(ref);
    if (existing.exists()) {
      await updateDoc(ref, {
        nodes,
        edges,
        updatedAt: serverTimestamp(),
      });
    } else {
      await setDoc(ref, {
        userId,
        sessionId,
        nodes,
        edges,
        updatedAt: serverTimestamp(),
      });
    }
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, path);
  }
}

export async function getSessionGraph(sessionId: string) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/graphs/current`;
  try {
    const snap = await getDoc(doc(db, 'users', userId, 'sessions', sessionId, 'graphs', 'current'));
    if (!snap.exists()) return null;
    const data = snap.data();
    return {
      session_id: sessionId,
      nodes: Array.isArray(data.nodes) ? data.nodes : [],
      edges: Array.isArray(data.edges) ? data.edges : [],
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, path);
  }
}

function sanitizeCodeAnalysis(raw: Record<string, unknown> | null | undefined) {
  const dsRaw = Array.isArray(raw?.data_structures_used) ? raw.data_structures_used : [];
  const dataStructures = dsRaw.slice(0, 15).map((item) => {
    const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
    return {
      name: clampStr(obj.name, 120),
      purpose: clampStr(obj.purpose, 400),
      operations: clampStr(obj.operations, 200),
    };
  });

  return {
    has_code: Boolean(raw?.has_code),
    language: clampStr(raw?.language, 64),
    problem_statement: clampStr(raw?.problem_statement, 3000),
    how_to_solve: clampStringList(raw?.how_to_solve, 20, 300),
    data_structures_used: dataStructures,
    complexity_summary: clampStr(raw?.complexity_summary, 300),
    annotated_solution_code: clampStr(raw?.annotated_solution_code, 20000),
  };
}

export async function saveSessionSummary(
  sessionId: string,
  skimming: {
    document_title?: string;
    executive_summary?: string;
    main_topic_highlights?: string[];
    coverage_note?: string;
    total_pages?: number;
    topics?: Array<Record<string, unknown>>;
    code_analysis?: Record<string, unknown> | null;
  }
) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/summaries/current`;
  const ref = doc(db, 'users', userId, 'sessions', sessionId, 'summaries', 'current');

  const payload = {
    documentTitle: clampStr(skimming.document_title, 300),
    executiveSummary: clampStr(skimming.executive_summary, 8000),
    mainTopicHighlights: clampStringList(skimming.main_topic_highlights, 20, 300),
    coverageNote: clampStr(skimming.coverage_note, 500),
    totalPages: Math.max(0, Math.min(1000, Math.round(Number(skimming.total_pages || 0)))),
    topics: Array.isArray(skimming.topics) ? skimming.topics.slice(0, 25) : [],
    codeAnalysis: sanitizeCodeAnalysis(skimming.code_analysis),
    updatedAt: serverTimestamp(),
  };

  try {
    const existing = await getDoc(ref);
    if (existing.exists()) {
      await updateDoc(ref, payload);
    } else {
      await setDoc(ref, {
        userId,
        sessionId,
        ...payload,
      });
    }
  } catch (err) {
    handleFirestoreError(err, OperationType.WRITE, path);
  }
}

export async function getSessionSummary(sessionId: string) {
  const userId = requireUid();
  const path = `users/${userId}/sessions/${sessionId}/summaries/current`;
  try {
    const snap = await getDoc(
      doc(db, 'users', userId, 'sessions', sessionId, 'summaries', 'current')
    );
    if (!snap.exists()) return null;
    const data = snap.data();
    return {
      document_title: String(data.documentTitle || ''),
      executive_summary: String(data.executiveSummary || ''),
      main_topic_highlights: Array.isArray(data.mainTopicHighlights)
        ? data.mainTopicHighlights
        : [],
      coverage_note: String(data.coverageNote || ''),
      total_pages: Number(data.totalPages || 0),
      topics: Array.isArray(data.topics) ? data.topics : [],
      code_analysis: data.codeAnalysis || null,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, path);
  }
}

// -----------------------------------------------------------------------------
// Saved Knowledge (/users/{userId}/savedKnowledge/{itemId})
// -----------------------------------------------------------------------------
export async function saveKnowledgeItem({
  title,
  content,
  category = 'Learning Notes',
  sourceReference = '',
}: {
  title: string;
  content: string;
  category?: string;
  sourceReference?: string;
}) {
  const userId = requireUid();
  const ref = doc(collection(db, 'users', userId, 'savedKnowledge'));
  const path = `users/${userId}/savedKnowledge/${ref.id}`;

  const cleanTitle = clampNonEmpty(title, 300, 'Saved Note');
  const cleanContent = clampNonEmpty(content, 20000, 'No content');
  const cleanCategory = clampNonEmpty(category, 64, 'Learning Notes');
  const cleanSource = clampStr(sourceReference, 300);

  try {
    await setDoc(ref, {
      userId,
      title: cleanTitle,
      content: cleanContent,
      category: cleanCategory,
      sourceReference: cleanSource,
      createdAt: serverTimestamp(),
    });
    return {
      id: ref.id,
      title: cleanTitle,
      content: cleanContent,
      category: cleanCategory,
      source_reference: cleanSource,
      created_at: new Date().toISOString(),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function listKnowledgeItems() {
  const userId = requireUid();
  const path = `users/${userId}/savedKnowledge`;
  try {
    const q = query(
      collection(db, 'users', userId, 'savedKnowledge'),
      where('userId', '==', userId),
      orderBy('createdAt', 'desc'),
      limit(100)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        title: String(data.title || ''),
        content: String(data.content || ''),
        category: String(data.category || 'Learning Notes'),
        source_reference: String(data.sourceReference || ''),
        created_at: toIso(data.createdAt),
      };
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, path);
  }
}

export async function deleteKnowledgeItem(itemId: string) {
  const userId = requireUid();
  const path = `users/${userId}/savedKnowledge/${itemId}`;
  try {
    await deleteDoc(doc(db, 'users', userId, 'savedKnowledge', itemId));
  } catch (err) {
    handleFirestoreError(err, OperationType.DELETE, path);
  }
}

// -----------------------------------------------------------------------------
// Quizzes & Learning Progress
// -----------------------------------------------------------------------------
export interface StoredQuizQuestion {
  id: string;
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
  topic: string;
}

export async function saveGeneratedQuiz({
  sessionId = '',
  title = 'AI Understanding Check Quiz',
  difficulty = 'beginner',
  questions,
}: {
  sessionId?: string | null;
  title?: string;
  difficulty?: string;
  questions: StoredQuizQuestion[];
}) {
  const userId = requireUid();
  const ref = doc(collection(db, 'users', userId, 'quizzes'));
  const path = `users/${userId}/quizzes/${ref.id}`;

  const cleanQuestions = (questions || []).slice(0, 20).map((q, idx) => ({
    id: clampNonEmpty(q.id, 64, `q-${idx + 1}`),
    question: clampNonEmpty(q.question, 1000, 'Question'),
    options: (q.options || []).slice(0, 4).map((o) => clampStr(o, 400)),
    correct_index: Math.max(0, Math.min(3, Math.round(Number(q.correct_index || 0)))),
    explanation: clampStr(q.explanation, 1500),
    topic: clampNonEmpty(q.topic, 150, 'Core Concepts'),
  }));

  const cleanDifficulty = ['beginner', 'intermediate', 'deep'].includes(difficulty)
    ? difficulty
    : 'beginner';
  const cleanTitle = clampNonEmpty(title, 300, 'AI Understanding Check Quiz');

  try {
    await setDoc(ref, {
      userId,
      sessionId: clampStr(sessionId, 128),
      title: cleanTitle,
      difficulty: cleanDifficulty,
      questions: cleanQuestions,
      totalQuestions: cleanQuestions.length,
      score: 0,
      percentage: 0,
      completed: false,
      completedAt: serverTimestamp(),
      createdAt: serverTimestamp(),
    });

    return {
      id: ref.id,
      title: cleanTitle,
      difficulty: cleanDifficulty,
      total_questions: cleanQuestions.length,
      questions: cleanQuestions.map((q) => ({
        id: q.id,
        question: q.question,
        question_text: q.question,
        options: q.options,
        topic: q.topic,
        topic_name: q.topic,
      })),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function submitQuizAttempt(quizId: string, answers: Record<string, number>) {
  const userId = requireUid();
  const path = `users/${userId}/quizzes/${quizId}`;
  const quizRef = doc(db, 'users', userId, 'quizzes', quizId);

  try {
    const snap = await getDoc(quizRef);
    if (!snap.exists()) {
      throw new Error('Quiz not found.');
    }
    const data = snap.data();
    const questions = (data.questions || []) as StoredQuizQuestion[];

    let score = 0;
    const missedTopics = new Set<string>();
    const results = questions.map((q) => {
      const selected = answers[q.id];
      const isCorrect = Number(selected) === Number(q.correct_index);
      if (isCorrect) score += 1;
      else if (q.topic) missedTopics.add(q.topic);
      return {
        question_id: q.id,
        question: q.question,
        selected_index: typeof selected === 'number' ? selected : null,
        correct_index: q.correct_index,
        correct_answer: q.correct_index,
        is_correct: isCorrect,
        explanation: q.explanation,
        topic: q.topic,
      };
    });

    const percentage = questions.length ? Math.round((score / questions.length) * 100) : 0;

    if (!data.completed) {
      const batch = writeBatch(db);
      batch.update(quizRef, {
        score,
        percentage,
        completed: true,
        completedAt: serverTimestamp(),
      });
      const eventRef = doc(collection(db, 'users', userId, 'learningProgress'));
      batch.set(eventRef, {
        userId,
        sessionId: clampStr(data.sessionId, 128),
        eventType: 'quiz',
        topic: clampNonEmpty(questions[0]?.topic, 200, 'Understanding Check'),
        score: percentage,
        selfReportedEffort: 0,
        feedback: '',
        createdAt: serverTimestamp(),
      });
      await batch.commit();
    }

    return {
      quiz_id: quizId,
      score,
      total_questions: questions.length,
      percentage,
      completed_at: new Date().toISOString(),
      recommended_revision_topics: Array.from(missedTopics),
      results,
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, path);
  }
}

export async function saveEffortFeedbackEvent({
  sessionId = '',
  selfReportedEffort,
  feedback = '',
}: {
  sessionId?: string | null;
  selfReportedEffort: number;
  feedback?: string;
}) {
  const userId = requireUid();
  const ref = doc(collection(db, 'users', userId, 'learningProgress'));
  const path = `users/${userId}/learningProgress/${ref.id}`;
  const rating = Math.max(1, Math.min(5, Math.round(Number(selfReportedEffort))));

  try {
    await setDoc(ref, {
      userId,
      sessionId: clampStr(sessionId, 128),
      eventType: 'effort_feedback',
      topic: 'Cognitive Effort',
      score: 0,
      selfReportedEffort: rating,
      feedback: clampStr(feedback, 2000),
      createdAt: serverTimestamp(),
    });
    return {
      id: ref.id,
      self_reported_effort: rating,
      created_at: new Date().toISOString(),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.CREATE, path);
  }
}

export async function getLearningProgressSummary() {
  const userId = requireUid();
  const quizzesPath = `users/${userId}/quizzes`;
  try {
    const [quizSnaps, eventSnaps] = await Promise.all([
      getDocs(
        query(
          collection(db, 'users', userId, 'quizzes'),
          where('userId', '==', userId),
          orderBy('createdAt', 'desc'),
          limit(20)
        )
      ),
      getDocs(
        query(
          collection(db, 'users', userId, 'learningProgress'),
          where('userId', '==', userId),
          orderBy('createdAt', 'desc'),
          limit(30)
        )
      ),
    ]);

    const completedQuizzes = quizSnaps.docs
      .map((d) => ({ id: d.id, ...d.data() }))
      .filter((q: Record<string, unknown>) => Boolean(q.completed));

    const averageScore = completedQuizzes.length
      ? Math.round(
          completedQuizzes.reduce(
            (sum: number, q: Record<string, unknown>) => sum + Number(q.percentage || 0),
            0
          ) / completedQuizzes.length
        )
      : 0;

    const topicMap = new Map<string, { total: number; attempts: number }>();
    for (const q of completedQuizzes as Array<Record<string, unknown>>) {
      const qs = Array.isArray(q.questions) ? (q.questions as StoredQuizQuestion[]) : [];
      const topicName = qs[0]?.topic || 'Core Concepts';
      const cur = topicMap.get(topicName) || { total: 0, attempts: 0 };
      cur.total += Number(q.percentage || 0);
      cur.attempts += 1;
      topicMap.set(topicName, cur);
    }

    const topics = Array.from(topicMap.entries()).map(([topicName, info]) => ({
      topic_name: topicName,
      attempts: info.attempts,
      estimated_mastery_score: Math.round(info.total / info.attempts),
    }));

    const effortEvent = eventSnaps.docs
      .map((d) => d.data())
      .find((e) => Number(e.selfReportedEffort || 0) >= 1);

    return {
      quizzes_completed: completedQuizzes.length,
      average_score: averageScore,
      average_accuracy_pct: averageScore,
      latest_effort_rating: effortEvent ? Number(effortEvent.selfReportedEffort) : null,
      topics,
      recent_attempts: completedQuizzes.slice(0, 10).map((q: Record<string, unknown>) => ({
        quiz_id: String(q.id),
        score: Number(q.score || 0),
        total_questions: Number(q.totalQuestions || 0),
        percentage: Number(q.percentage || 0),
        completed_at: toIso(q.completedAt),
      })),
    };
  } catch (err) {
    handleFirestoreError(err, OperationType.LIST, quizzesPath);
  }
}
