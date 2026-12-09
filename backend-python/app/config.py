"""
Application configuration loaded from environment variables and .env file.
"""

from pydantic_settings import BaseSettings
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    # Server
    server_port: int = 8081

    # MongoDB
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "leafai_hub")

    # JWT
    jwt_secret: str = os.getenv("JWT_SECRET", "leafai-hub-secret-key-change-in-production-min-256-bits")
    jwt_expiration: int = int(os.getenv("JWT_EXPIRATION", 86400000))  # milliseconds (24 hours)

    # File Upload
    upload_dir: str = os.getenv("UPLOAD_DIR", "uploads")
    max_file_size: int = int(os.getenv("MAX_FILE_SIZE", 10485760))  # 10MB

    # ML Service
    ml_service_url: str = os.getenv("ML_SERVICE_URL", "http://localhost:5000")
    ml_service_timeout: int = int(os.getenv("ML_SERVICE_TIMEOUT", 30000))  # milliseconds

    # CORS
    cors_origins: str = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    @property
    def jwt_expiration_seconds(self) -> int:
        return self.jwt_expiration // 1000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
