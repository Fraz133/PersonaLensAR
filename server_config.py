from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Map .env names to what the code expects
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""
    
    # Support the names used in your .env specifically
    QDRANT_CLOUD_URL: str = ""
    QDRANT_CLOUD_API_KEY: str = ""
    
    GEMINI_API_KEY: str = ""
    APIFY_API_TOKEN: str = ""
    
    QDRANT_LOCAL_PATH: str = "./data/qdrant_storage"
    QDRANT_COLLECTION: str = "university_faces"
    INSIGHTFACE_MODEL: str = "buffalo_sc"
    CTX_ID: int = 0
    CONFIDENCE_THRESHOLD: float = 0.10
    TOP_K: int = 3
    CRAWL_DUMMY_MODE: bool = False
    CRAWL_TIMEOUT_SECONDS: int = 45
    REDIS_URL: str = "redis://localhost:6379"
    USE_REDIS: bool = False
    MAX_IMAGE_SIZE: int = 640

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Bridge the names if only the 'CLOUD' versions were provided in .env
        if not self.QDRANT_URL and self.QDRANT_CLOUD_URL:
            self.QDRANT_URL = self.QDRANT_CLOUD_URL
        if not self.QDRANT_API_KEY and self.QDRANT_CLOUD_API_KEY:
            self.QDRANT_API_KEY = self.QDRANT_CLOUD_API_KEY

settings = Settings()