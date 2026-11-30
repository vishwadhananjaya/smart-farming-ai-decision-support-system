
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from dotenv import load_dotenv
from jwt import InvalidTokenError


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

SECRET_KEY = os.getenv("JWT_SECRET_KEY")

ALGORITHM = "HS256"
EXPIRE_MINUTES = 60


if not SECRET_KEY or len(SECRET_KEY) < 32:
    raise RuntimeError(
        "A secure JWT_SECRET_KEY must be configured in .env"
    )


def create_access_token(farmer_id: int) -> str:
    now = datetime.now(timezone.utc)

    payload = {
        "sub": str(farmer_id),
        "type": "farmer_access",
        "iat": now,
        "exp": now + timedelta(minutes=EXPIRE_MINUTES),
    }

    return jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )


def verify_access_token(token: str) -> int | None:
    try:
        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp", "iat"]},
        )

        if payload.get("type") != "farmer_access":
            return None

        farmer_id = int(payload["sub"])

        if farmer_id <= 0:
            return None

        return farmer_id

    except (InvalidTokenError, ValueError, TypeError):
        return None
