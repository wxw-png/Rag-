"""配置加载：从 .env 读所有运行时参数"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 路径(全部转绝对路径,避免不同目录启动时找不到)
ROOT = Path(__file__).parent.parent
CHROMA_PATH = ROOT / os.getenv("CHROMA_PATH", "./data/chroma_db").lstrip("./")
DOCS_PATH = ROOT / os.getenv("DOCS_PATH", "./data/docs").lstrip("./")

# LLM
API_KEY = os.getenv("API_KEY", "ollama")
BASE_URL = os.getenv("BASE_URL", "http://localhost:11434/v1")
MODEL = os.getenv("MODEL", "qwen2.5:7b")

# Embedding
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 服务
SERVICE_KEY = os.getenv("SERVICE_KEY", "change-me-in-prod")