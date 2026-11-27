import {
  deleteUserDocument,
  getUserDocumentContent,
  getUserDocumentStatus,
  listUserDocuments,
  saveExtractedDocument,
} from '../lib/firestoreService.ts';
import { apiRequest } from './api.js';

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append('file', file);
  const extracted = await apiRequest('/documents/extract', {
    method: 'POST',
    body: formData,
  });
  return saveExtractedDocument(extracted);
}

export async function listDocuments() {
  return listUserDocuments();
}

export async function getDocumentStatus(documentId) {
  return getUserDocumentStatus(documentId);
}

export async function getDocumentContent(documentId) {
  return getUserDocumentContent(documentId);
}

export async function deleteDocument(documentId) {
  return deleteUserDocument(documentId);
}

export async function downloadDocumentBlob(documentId) {
  const content = await getUserDocumentContent(documentId);
  const text = (content.pages || [])
    .map((p) => `--- Page ${p.page_number} ---\n${p.extracted_text}`)
    .join('\n\n');
  return new Blob([text], { type: 'text/plain;charset=utf-8' });
}
