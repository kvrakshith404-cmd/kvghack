import { onAuthStateChanged, signInWithPopup, signOut } from 'firebase/auth';
import { auth, googleAuthProvider } from '../lib/firebase.ts';
import {
  getUserProfile,
  syncUserProfile,
  updateUserProfileName,
} from '../lib/firestoreService.ts';
import { clearAccessToken, setAccessToken } from './api.js';

export async function signInWithGoogle() {
  const credential = await signInWithPopup(auth, googleAuthProvider);
  const idToken = await credential.user.getIdToken();
  setAccessToken(idToken);
  const user = await syncUserProfile(credential.user);
  return { access_token: idToken, user };
}

export async function restoreSession() {
  const firebaseUser = await new Promise((resolve) => {
    const unsubscribe = onAuthStateChanged(
      auth,
      (user) => {
        unsubscribe();
        resolve(user);
      },
      () => {
        unsubscribe();
        resolve(null);
      }
    );
  });

  if (!firebaseUser) {
    clearAccessToken();
    return null;
  }

  const idToken = await firebaseUser.getIdToken();
  setAccessToken(idToken);
  const user = await syncUserProfile(firebaseUser);
  return { access_token: idToken, user };
}

export async function logout() {
  try {
    await signOut(auth);
  } finally {
    clearAccessToken();
  }
}

export async function fetchProfile() {
  return getUserProfile();
}

export async function updateProfile(fullName) {
  return updateUserProfileName(fullName);
}
