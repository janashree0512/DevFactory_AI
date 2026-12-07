'''Authentication utilities for the Library API.

This module provides:
- Password hashing (simple SHA‑256 based for demonstration).
- User lookup against the SQLite database defined in ``src.db``.
- JWT token creation and verification using ``python-jose``.
- FastAPI router exposing a ``/api/v1/login`` endpoint that returns a
  bearer token on successful authentication.

The implementation is deliberately lightweight and avoids heavy
dependencies such as ``passlib``; in a production system you would replace
the hashing logic with a stronger algorithm (e.g. bcrypt) and store the
secret key securely.
'''

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

import sqlite3
from fastapi import APIRouter, Depends, HTTPException, status
from jose import JWTError, jwt
from pydantic import BaseModel

from .db import get_connection
from .models import User

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# In a real deployment the secret should be loaded from an environment
# variable or a secret manager.  For the purpose of this exercise we fall
# back to a hard‑coded value if the variable is missing.
SECRET_KEY: str = os.getenv("LIBRARY_JWT_SECRET", "change_me_to_a_random_secret")
ALGORITHM: str = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

router = APIRouter()

# ---------------------------------------------------------------------------
# Pydantic schemas used by the login endpoint
# ---------------------------------------------------------------------------
class Token(BaseModel):
    """Schema returned after a successful login.

    Attributes
    ----------
    access_token: str
        The JWT token that can be used as a Bearer token.
    token_type: str
        Always ``"bearer"`` – kept for compatibility with the FastAPI
        security utilities.
    """

    access_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    """Data stored inside the JWT payload.

    Only the username is required for the current use‑case.
    """

    username: Optional[str] = None


class LoginRequest(BaseModel):
    """Payload expected by the ``/login`` endpoint.

    ``username`` and ``password`` are required strings.
    """

    username: str
    password: str


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _hash_password(password: str) -> str:
    """Return a deterministic SHA‑256 hash of *password*.

    This is **not** suitable for production use – it lacks salting and a
    slow work factor.  It is sufficient for the educational purposes of
    this repository.
    """

    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def get_user(username: str) -> Optional[User]:
    """Retrieve a :class:`User` instance from the database.

    Parameters
    ----------
    username: str
        The unique username to look up.

    Returns
    -------
    Optional[User]
        ``User`` object if found, otherwise ``None``.
    """

    conn = get_connection()
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return None
    # Convert the sqlite Row to a dict compatible with the Pydantic model.
    user_dict: Dict[str, Any] = {k: row[k] for k in row.keys()}
    return User(**user_dict)


def authenticate_user(username: str, password: str) -> Optional[User]:
    """Validate *username*/*password* pair.

    Returns the corresponding ``User`` on success, otherwise ``None``.
    """

    user = get_user(username)
    if not user:
        return None
    if user.hashed_password != _hash_password(password):
        return None
    return user


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT token encoding *data*.

    Parameters
    ----------
    data: dict
        Arbitrary payload that will be JSON‑encoded into the token.
    expires_delta: Optional[timedelta]
        Custom expiration; if omitted the default ``ACCESS_TOKEN_EXPIRE_MINUTES``
        is used.
    """

    to_encode = data.copy()
    now = datetime.utcnow()
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire, "iat": now})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def verify_token(token: str) -> TokenData:
    """Decode *token* and return the embedded :class:`TokenData`.

    Raises
    ------
    HTTPException
        If the token is invalid or expired.
    """

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: Optional[str] = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    return token_data


def get_current_user(token: str = Depends(lambda: None)) -> User:
    """FastAPI dependency that extracts the current user from a JWT.

    The ``token`` parameter is injected by FastAPI's ``OAuth2PasswordBearer``
    dependency in the actual route definitions (not shown here).  For the
    purpose of this module we keep the signature generic – callers can
    provide the token string directly.
    """

    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token_data = verify_token(token)
    user = get_user(token_data.username)  # type: ignore[arg-type]
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user

# ---------------------------------------------------------------------------
# FastAPI router
# ---------------------------------------------------------------------------
@router.post("/api/v1/login", response_model=Token)
def login(request: LoginRequest) -> Token:
    """Authenticate a user and return a JWT token.

    The endpoint expects a JSON body with ``username`` and ``password``.
    On success a bearer token is returned; on failure a ``401`` error is
    raised.
    """

    user = authenticate_user(request.username, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token)
