from dotenv import find_dotenv
from pydantic import computed_field
from pydantic_settings import BaseSettings
import torch
import os


class Settings(BaseSettings):
    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    IMAGE_DPI: int = 192
    MIN_PDF_IMAGE_DIM: int = 1024
    MIN_IMAGE_DIM: int = 1536
    MODEL_CHECKPOINT: str = "datalab-to/chandra"
    TORCH_DEVICE: str | None = "cuda:2"
    MAX_OUTPUT_TOKENS: int = 2048
    TORCH_ATTN: str | None = None
    BBOX_SCALE: int = 1024

    # vLLM server settings
    VLLM_API_KEY: str = "EMPTY"
    VLLM_API_BASE: str = "http://10.0.0.17:8005/v1"
    VLLM_MODEL_NAME: str = "Chandra"
    VLLM_GPUS: str = "0"
    MAX_VLLM_RETRIES: int = 1

    # SGLang server settings
    SGLANG_API_KEY: str = "EMPTY"
    SGLANG_API_BASE: str = "http://10.0.18:8005/v1"
    SGLANG_MODEL_NAME: str = "Chandra"
    SGLANG_GPUS: str = "1"
    MAX_SGLANG_RETRIES: int = 1

    @computed_field
    @property
    def TORCH_DTYPE(self) -> torch.dtype:
        return torch.bfloat16

    class Config:
        env_file = find_dotenv("local.env")
        extra = "ignore"


settings = Settings()
