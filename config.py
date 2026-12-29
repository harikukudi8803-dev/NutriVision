import os
from pathlib import Path
from dotenv import load_dotenv


# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

INSTANCE_DIR = BASE_DIR / "instance"
UPLOAD_DIR = BASE_DIR / "uploads"

INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. DATABASE CONFIGURATION
# =========================================================

_db_url = os.environ.get(
    "DATABASE_URL",
    f"sqlite:///{(INSTANCE_DIR / 'nutrivision.db').as_posix()}",
)

# Convert older PostgreSQL URL format if necessary
if _db_url.startswith("postgres://"):
    _db_url = _db_url.replace(
        "postgres://",
        "postgresql://",
        1,
    )


# =========================================================
# 3. SQLALCHEMY ENGINE OPTIONS
# =========================================================

_engine_options = {}

if _db_url.startswith(("postgresql://", "postgresql+psycopg2://")):

    _engine_options = {
        # Check connections before using them
        "pool_pre_ping": True,

        # Recycle connections every 5 minutes
        "pool_recycle": 300,

        # Wait up to 30 seconds for a connection
        "pool_timeout": 30,

        # PostgreSQL SSL connection
        "connect_args": {
            "sslmode": "require",
            "connect_timeout": 10,
        },
    }


# =========================================================
# 4. FLASK CONFIGURATION
# =========================================================

class Config:

    # Security
    SECRET_KEY = os.environ.get(
        "SECRET_KEY",
        "dev-only-change-this-in-production",
    )

    # Database
    SQLALCHEMY_DATABASE_URI = _db_url

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    SQLALCHEMY_ENGINE_OPTIONS = _engine_options

    # File uploads
    UPLOAD_FOLDER = str(UPLOAD_DIR)

    MAX_CONTENT_LENGTH = 10 * 1024 * 1024

    # Session security
    SESSION_COOKIE_HTTPONLY = True

    SESSION_COOKIE_SAMESITE = "Lax"

    SESSION_COOKIE_SECURE = (
        os.environ.get("SESSION_COOKIE_SECURE", "0") == "1"
    )
