"""Runtime configuration, read from environment variables / .env only."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunables come from env (see .env.example); nothing secret is committed."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    database_url: str = "sqlite:///risklens.db"
    redis_url: str = "redis://localhost:6379/0"
    use_fakeredis: bool = True  # dev/test mode when no Redis server is available

    model_path: str = "models/xgb_fraud.json"
    metadata_path: str = "models/metadata.json"

    api_keys: str = "dev-key-change-me"
    rate_limit_rps: float = 100.0
    rate_limit_burst: float = 200.0

    max_amount: float = 100_000.0
    velocity_block_1m: int = 15
    checkpoint_every: int = 10
    audit_enabled: bool = True

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
