"""API Key 认证"""
from fastapi import Header, HTTPException, status
from backend.config import SERVICE_KEY


def verify_key(x_api_key: str = Header(..., description="服务认证 Key")):
    if x_api_key != SERVICE_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的 API Key",
        )