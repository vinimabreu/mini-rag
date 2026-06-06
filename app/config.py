from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration in one place, loaded from environment / .env.

    This is the 'config layer'. Keeping settings here, instead of scattered
    os.getenv calls across the codebase, is one of the first things a reviewer
    checks for. One source of truth, easy to change, easy to test.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str
    claude_model: str = "claude-sonnet-4-6"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_path: str = "./chroma_data"
    collection_name: str = "documents"
    chunk_size: int = 800       # characters per chunk
    chunk_overlap: int = 150    # overlap so an idea is not cut in half
    top_k: int = 4              # how many chunks to retrieve per question


settings = Settings()
