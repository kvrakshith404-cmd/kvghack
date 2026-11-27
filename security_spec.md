# KNOWFLOW AI Firestore Security Specification

## 1. Data Invariants
1. **Strict Ownership Isolation**: Every document under `/users/{userId}` and its subcollections (`documents`, `chunks`, `sessions`, `messages`, `graphs`, `summaries`, `savedKnowledge`, `quizzes`, `learningProgress`) belongs strictly to `userId == request.auth.uid`, and `request.auth.token.email_verified == true` is required for all writes.
2. **PII Isolation**: User profiles at `/users/{userId}` contain `email` and `fullName`. No other user may read, list, create, update, or delete another user's profile or subcollections.
3. **Immutable Role & Ownership**: On `/users/{userId}`, `role` is locked to `'researcher'` on create and is immutable on update. All `userId`, `uid`, `documentId`, `sessionId`, and `createdAt` fields are immutable once created.
4. **Master Gate Parent Integrity**: Every subcollection (`chunks`, `messages`, `graphs`, `summaries`) verifies via `exists()` / `get()` that the parent document (`/documents/{docId}` or `/sessions/{sessionId}`) exists and belongs to `request.auth.uid` on write.
5. **Terminal State Locking**: Once a `QuizRecord` reaches `completed == true`, no subsequent client updates are allowed to alter the score, percentage, or questions.
6. **Strict Timestamp & Boundary Enforcement**: All `createdAt` / `updatedAt` / `uploadedAt` timestamps must equal `request.time`. All strings and bounded arrays enforce `.size()` upper limits to prevent resource exhaustion attacks.

## 2. The "Dirty Dozen" Attack Payloads (All Must Return `PERMISSION_DENIED`)
1. **Cross-User Profile Read**: User B (`uid: "user_b"`) attempts `get(/users/user_a)` -> DENIED.
2. **PII Directory Scraping**: User B attempts `list(/users)` -> DENIED.
3. **Privilege Escalation (Role Self-Assignment)**: User A creates `/users/user_a` with `{ role: "admin", ... }` -> DENIED (`role == 'researcher'` enforced).
4. **Role Mutation on Update**: User A updates `/users/user_a` changing `role` to `"admin"` -> DENIED (`affectedKeys().hasOnly(['fullName', 'updatedAt'])`).
5. **Shadow / Ghost Field Injection**: User A creates `/users/user_a/savedKnowledge/item1` with extra field `isVerified: true` -> DENIED (`hasOnly` enforced).
6. **Unverified Email Write**: User A with `email_verified: false` attempts write -> DENIED (`isVerifiedSignedIn()` requires `email_verified == true`).
7. **Owner Spoofing**: User A writes `/users/user_a/documents/doc1` with `userId: "user_b"` -> DENIED (`data.userId == userId && userId == request.auth.uid`).
8. **Orphaned Chunk Write**: User A writes `/users/user_a/documents/missing_doc/chunks/c1` where `missing_doc` does not exist -> DENIED (Master Gate `exists()` check).
9. **Path Variable ID Poisoning**: User A creates `/users/user_a/sessions/<2000-char-id>` -> DENIED (`isValidId(sessionId)` enforces `<= 128` and regex `^[a-zA-Z0-9_\-]+$`).
10. **Client Timestamp Forgery**: User A creates `/users/user_a/sessions/s1` with `createdAt` backdated by 1 year -> DENIED (`createdAt == request.time`).
11. **Terminal Quiz Score Tampering**: User A updates `/users/user_a/quizzes/q1` after `completed == true` to raise `score` -> DENIED (`existing().completed == false` enforced on update).
12. **Unbounded Array / Payload Exhaustion**: User A creates `/users/user_a/sessions/s1` with `attachments` array of 50 strings or a 50KB `title` -> DENIED (`attachments.size() <= 20` and `title.size() <= 200`).
