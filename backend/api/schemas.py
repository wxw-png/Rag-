"""Pydantic 请求 / 响应模型

Pydantic 干两件事:
  1. 自动校验:用户传错了类型直接返 422, 不用手写 if/else
  2. 自动生成 OpenAPI 文档:Swagger UI 里能直接看到字段说明
"""
from typing import List
from pydantic import BaseModel, Field


# ===== /health =====
class HealthResponse(BaseModel):
    status: str = Field(description="服务状态, 正常时为 ok")
    doc_count: int = Field(description="知识库当前 chunk 总数")


# ===== /upload =====
class UploadResponse(BaseModel):
    filename: str = Field(description="上传的文件名")
    chunks: int = Field(description="本次入库的 chunk 数")
    total_chunks: int = Field(description="入库后知识库 chunk 总数")


# ===== /chat =====
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, description="用户问题")


class SourceItem(BaseModel):
    source: str = Field(description="来源文件名")
    content: str = Field(description="原文片段")


class ChatResponse(BaseModel):
    answer: str = Field(description="LLM 生成的答案")
    sources: List[SourceItem] = Field(description="检索到的参考文档片段")
