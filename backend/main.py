"""服务入口:python -m backend.main"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import router

app = FastAPI(
    title="RAG 知识库问答系统",
    description="基于 LangChain + Chroma 的本地 RAG 服务",
    version="0.1.0",
)

# 允许 Streamlit 跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 生产环境改成具体域名
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    # 注意: Windows 上 8000 经常被 Hyper-V/WSL 保留 → WinError 10013
    # 用 8765(随机偏门端口)避坑;127.0.0.1 比 0.0.0.0 权限要求低
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8765, reload=True)
