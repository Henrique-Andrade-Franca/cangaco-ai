
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Cangaço AI"
    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"
    data_dir: Path = PROJECT_ROOT / "data"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CANGACO_AI_",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
