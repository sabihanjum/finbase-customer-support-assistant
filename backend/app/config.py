"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")
load_dotenv(PROJECT_ROOT / ".env")


DOCUMENT_CATEGORIES: Dict[str, Dict[str, str]] = {
    "sample_1.pdf": {
        "category": "fixed_deposits_wealth",
        "label": "Fixed Deposits & Wealth",
        "short_title": "FD & Wealth Master Guidelines",
    },
    "sample_2.pdf": {
        "category": "payments_upi",
        "label": "Payments, UPI & Refunds",
        "short_title": "Payments, UPI & Refund SOP",
    },
    "sample_3.pdf": {
        "category": "credit_cards",
        "label": "Credit Cards",
        "short_title": "Credit Cards Handbook",
    },
    "sample_4.pdf": {
        "category": "savings_banking",
        "label": "Savings Accounts & Banking",
        "short_title": "Digital Savings Operations Manual",
    },
    "sample_5.pdf": {
        "category": "personal_loans",
        "label": "Personal Loans",
        "short_title": "Personal Loans Master Policy",
    },
    "sample_6.pdf": {
        "category": "kyc_security",
        "label": "KYC, Compliance & Security",
        "short_title": "KYC & Security Master Document",
    },
}

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "fixed_deposits_wealth": [
        "fixed deposit", "fd ", "fd?", "senior citizen", "premature", "liquidation",
        "tds", "15g", "15h", "mutual fund", "sip", "digital gold", "silver",
        "cryptocurrency", "crypto", "bitcoin", "ethereum", "agricultural", "farmland",
        "intraday", "compounding", "dicgc", "swp", "sgb",
    ],
    "payments_upi": [
        "upi", "refund", "reversal", "auto-reversal", "failed transaction",
        "chargeback", "provisional credit", "dispute", "pin reset", "cooling period",
        "u69", "merchant dispute", "utr", "response code", "payment failed",
    ],
    "credit_cards": [
        "credit card", "neo card", "luxe card", "metal card", "neo ", "luxe ", "metal ",
        "cashback", "annual fee", "joining fee", "lounge", "markup", "forex",
        "minimum amount due", "mad ", "grace period", "credit limit", "apr",
        "cash withdrawal", "billing cycle", "reward", "cardholder",
    ],
    "savings_banking": [
        "savings account", "zero balance", "minimum balance", "imps", "neft", "rtgs",
        "atm withdrawal", "debit card", "virtual debit", "physical debit", "tier",
        "account closure", "interest slab", "banking",
    ],
    "personal_loans": [
        "personal loan", "loan", "foreclosure", "prepayment", "part-payment",
        "part-prepayment", "emi", "bounce", "cibil", "credit score", "tenure",
        "processing fee", "noc", "lien", "salaried", "self-employed", "borrower",
        "underwriting", "disbursal",
    ],
    "kyc_security": [
        "kyc", "video kyc", "v-kyc", "aadhaar", "pan card", "passport", "driving license",
        "voter id", "ovd", "dormant", "inactivity", "reactivate", "fraud", "zero liability",
        "helpline", "freeze", "two-factor", "2fa", "mfa", "sim swap", "phishing",
        "unauthorized", "unauthorised",
    ],
}


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    """Typed runtime configuration."""

    APP_TITLE: str = "FinBase AI Customer Support Assistant"
    APP_VERSION: str = "1.0.0"

    DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(BACKEND_DIR / "data")))
    VECTOR_DB_PATH: Path = Path(os.getenv("VECTOR_DB_PATH", str(BACKEND_DIR / "vector_store")))
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "finbase_knowledge_base")

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "700"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    ENABLE_DEDUP: bool = _env_bool("ENABLE_DEDUP", True)

    # Embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "Qdrant/all-MiniLM-L6-v2-onnx")
    EMBEDDING_BACKEND: str = os.getenv("EMBEDDING_BACKEND", "auto")  # auto | onnx | sentence_transformers
    EMBEDDING_MAX_LENGTH: int = int(os.getenv("EMBEDDING_MAX_LENGTH", "256"))

    # Retrieval
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "4"))
    RETRIEVAL_CANDIDATE_K: int = int(os.getenv("RETRIEVAL_CANDIDATE_K", "12"))
    RETRIEVAL_MODE: str = os.getenv("RETRIEVAL_MODE", "hybrid")  # hybrid | dense | bm25
    DENSE_WEIGHT: float = float(os.getenv("DENSE_WEIGHT", "0.65"))
    BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.35"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))
    # Dense cosine similarity threshold below which a query is considered out-of-scope
    MIN_DENSE_SIMILARITY: float = float(os.getenv("MIN_DENSE_SIMILARITY", "0.32"))
    # Combined relevance threshold (0-1 normalized) for abstention safeguard
    MIN_RELEVANCE_SCORE: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.34"))

    # LLM
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto")  # auto | gemini | openai | extractive
    LLM_API_KEY: str = (
        os.getenv("LLM_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    )
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or ""
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY") or ""
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_TIMEOUT_SECONDS: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
    ALLOW_EXTRACTIVE_FALLBACK: bool = _env_bool("ALLOW_EXTRACTIVE_FALLBACK", True)

    # Conversation memory
    MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))

    # CORS
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "http://localhost:5173")

    @property
    def cors_origins(self) -> List[str]:
        raw = os.getenv(
            "CORS_ORIGINS",
            f"{self.FRONTEND_URL},http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        )
        return [o.strip() for o in raw.split(",") if o.strip()]


settings = Settings()
