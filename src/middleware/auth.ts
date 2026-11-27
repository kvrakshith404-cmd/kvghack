import type { NextFunction, Request, Response } from 'express';
import type { DecodedIdToken } from 'firebase-admin/auth';
import { adminAuth } from '../lib/firebase-admin.ts';

export interface AuthRequest extends Request {
  user?: DecodedIdToken;
  authUser?: {
    uid: string;
    email: string;
    fullName: string;
    role: string;
  };
}

export const requireAuth = async (
  req: AuthRequest,
  res: Response,
  next: NextFunction
) => {
  const authHeader = req.headers.authorization;
  if (!authHeader || !authHeader.startsWith('Bearer ')) {
    return res.status(401).json({
      error: {
        code: 'UNAUTHORIZED',
        message: 'Sign in required to access your workspace.',
      },
    });
  }

  const token = authHeader.slice('Bearer '.length).trim();
  if (!token) {
    return res.status(401).json({
      error: {
        code: 'UNAUTHORIZED',
        message: 'Authentication token is missing.',
      },
    });
  }

  try {
    const decodedToken = await adminAuth.verifyIdToken(token);
    req.user = decodedToken;
    const safeEmail = decodedToken.email || `${decodedToken.uid}@users.knowflow.local`;
    const resolvedName =
      (typeof decodedToken.name === 'string' && decodedToken.name.trim()) ||
      safeEmail.split('@')[0] ||
      'Researcher';

    req.authUser = {
      uid: decodedToken.uid,
      email: safeEmail,
      fullName: resolvedName,
      role: 'researcher',
    };

    next();
  } catch (error) {
    console.error('Error verifying Firebase ID token:', error);
    return res.status(401).json({
      error: {
        code: 'INVALID_TOKEN',
        message: 'Your session has expired. Please sign in again.',
      },
    });
  }
};
