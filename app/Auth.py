from jose import jwt, JWTError
from datetime import datetime, timedelta,UTC
from app.config import JWT_SECRET
from fastapi import HTTPException, status

ALGORITHM = "HS256"

def create_token(username: str):
    expire = datetime.now(UTC) + timedelta(hours=2)
    payload = {"sub": username, "exp": expire}
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)

def verify_token(token: str) -> str:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])

        username = payload.get("sub")

        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token: username missing"
            )

        return username   # 👈 return ONLY username

    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token validation failed"
        )