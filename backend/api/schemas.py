"""Pydantic 请求 / 响应模型"""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    doc_count: int = 0


# Day 2 会加:
# class ChatRequest, ChatResponse, UploadResponse...
