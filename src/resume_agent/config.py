from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    llm_provider: str = "mock"; llm_base_url: str = ""; llm_api_key: str = ""
    primary_llm: str = "primary-mock"; checker_llm: str = "checker-mock"; fallback_llm: str = "fallback-mock"
    embedding_provider: str = "mock"; embedding_model: str = "mock-embedding"; embedding_dim: int = 1024
    embedding_api_key: str = ""; embedding_base_url: str = ""
    database_url: str = "sqlite+aiosqlite:///./data/resume_agent.db"
    scoring_policy_path: str = "./config/scoring_policy.yaml"; api_base_url: str = "http://127.0.0.1:8000"
    data_dir: str = "./data"; max_upload_mb: int = 10; max_resume_pages: int = 20
    resume_concurrency: int = 3; llm_concurrency: int = 4
    llm_request_timeout_seconds: float = 45.0
    demo_inject_checker_fault: bool = True
    ocr_enabled: bool = False; pii_retention_days: int = 30; log_level: str = "INFO"
    def validate_runtime(self) -> None:
        if self.llm_provider != "mock" and (not self.llm_api_key or not self.primary_llm or not self.checker_llm):
            raise RuntimeError("external LLM requires key, primary model and checker model")
        if self.llm_provider != "mock" and self.primary_llm == self.checker_llm:
            raise RuntimeError("PRIMARY_LLM and CHECKER_LLM must be heterogeneous")
        if self.embedding_dim <= 0:
            raise RuntimeError("EMBEDDING_DIM must be positive and match the vector column")
        if self.llm_request_timeout_seconds <= 0:
            raise RuntimeError("LLM_REQUEST_TIMEOUT_SECONDS must be positive")
        Path(self.data_dir).mkdir(parents=True, exist_ok=True, mode=0o700)

@lru_cache
def settings() -> Settings: return Settings()
