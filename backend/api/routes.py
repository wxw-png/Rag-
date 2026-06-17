"""API 路由(Day 1 只有健康检查,Day 2 加 RAG 接口)"""
from fastapi import APIRouter, Depends
from backend.auth import verify_key
from backend.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["系统"])
def health():
    """健康检查(无需认证),验证服务起来了"""
    return HealthResponse(status="ok", doc_count=0)


@router.get("/ping", dependencies=[Depends(verify_key)], tags=["系统"])
def ping():
    """认证验证(需要 X-Api-Key 头),Day 1 测认证逻辑"""
    return {"message": "pong, key 验证通过"}
