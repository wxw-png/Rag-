"""API 路由

接口清单:
  GET  /health           健康检查(公开, 返回真实 chunk 数)
  GET  /ping             认证测试(需 X-Api-Key)
  POST /upload           上传文档入库(需认证)
  POST /chat             RAG 问答(需认证)
  DELETE /knowledge      清空知识库(需认证, 调试用)
"""
import json
import shutil

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, status
from fastapi.responses import StreamingResponse

from backend.auth import verify_key
from backend.config import DOCS_PATH
from backend.api.schemas import (
    HealthResponse,
    UploadResponse,
    ChatRequest,
    ChatResponse,
    SourceItem,
)
from backend.rag.loader import load_and_split
from backend.rag.vectorstore import add_documents, count, clear, delete_by_source
from backend.rag.chain import chat, chat_stream, retrieve_sources


router = APIRouter()


def _friendly_error(e: Exception) -> str:
    """把底层异常翻译成用户能看懂的中文提示

    RAG 问答最常见的三类错误:
      - LLM key 失效 / 余额不足 → DeepSeek 返回 401/402, openai 库抛含 "401"/"credit" 的错
      - Ollama 没启动 → embedding 连不上, 报 ConnectionError
      - 其他 → 兜底提示

    面试点: 生产系统不能把 Python 堆栈直接甩给用户, 要转成可读提示。
    """
    text = str(e).lower()
    if "401" in text or "invalid" in text and "key" in text:
        return "LLM 认证失败: API Key 无效或已过期, 请检查后端 .env 配置。"
    if "402" in text or "insufficient" in text or "balance" in text or "quota" in text:
        return "LLM 调用失败: 账户余额不足或额度用尽, 请充值后重试。"
    if "connect" in text or "connection" in text or "refused" in text:
        return "连接失败: 请确认 Ollama(embedding)已启动、LLM 服务地址可达。"
    return f"服务出错: {e}"


@router.get("/health", response_model=HealthResponse, tags=["系统"])
def health():
    """健康检查(无需认证), 返回 chunk 总数"""
    return HealthResponse(status="ok", doc_count=count())


@router.get("/ping", dependencies=[Depends(verify_key)], tags=["系统"])
def ping():
    """认证测试(需 X-Api-Key)"""
    return {"message": "pong, key 验证通过"}


@router.post(
    "/upload",
    response_model=UploadResponse,
    dependencies=[Depends(verify_key)],
    tags=["知识库"],
)
async def upload(file: UploadFile = File(...)):
    """上传文档入库

    - 接收 multipart 文件
    - 临时保存到 data/docs/, loader 加载并切分
    - 入库到 Chroma
    - 返回本次入库的 chunk 数 + 库总数
    """
    # 1. 保存上传的文件到 data/docs/(用文件名做 key, 同名会覆盖)
    DOCS_PATH.mkdir(parents=True, exist_ok=True)
    save_path = DOCS_PATH / file.filename

    try:
        with save_path.open("wb") as f:
            # UploadFile.file 是底层文件对象, shutil.copyfileobj 流式拷贝(大文件不爆内存)
            shutil.copyfileobj(file.file, f)
    finally:
        file.file.close()

    # 2. 加载 + 分块
    try:
        chunks = load_and_split(str(save_path))
    except ValueError as e:
        # 不支持的文件类型, loader 抛 ValueError → 删临时文件, 返 400
        save_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    # 3. 去重: 同名文件先删旧 chunk, 避免重复上传导致向量库膨胀
    replaced = delete_by_source(file.filename)

    # 4. 入库新 chunk
    added = add_documents(chunks)

    return UploadResponse(
        filename=file.filename,
        chunks=added,
        total_chunks=count(),
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_key)],
    tags=["问答"],
)
def chat_endpoint(req: ChatRequest):
    """RAG 问答(非流式, 一次性返完整答案)

    - 检索 top-k 相关 chunk
    - 拼 prompt 调 LLM
    - 返回答案 + sources
    """
    try:
        result = chat(req.question)
    except Exception as e:
        # 非流式接口还没开始返回, 可以正常用 HTTP 500 + 友好提示
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=_friendly_error(e),
        )
    return ChatResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
    )


@router.post(
    "/chat/stream",
    dependencies=[Depends(verify_key)],
    tags=["问答"],
)
def chat_stream_endpoint(req: ChatRequest):
    """RAG 问答(流式, SSE 打字机效果)

    响应格式: Server-Sent Events (SSE), 每行一个事件
      data: {"type": "sources", "sources": [...]}       ← 第一行推 sources
      data: {"type": "token", "text": "员"}              ← 之后逐 token 推
      data: {"type": "token", "text": "工"}
      data: {"type": "token", "text": "满"}
      ...
      data: {"type": "error", "message": "..."}          ← 出错时推(如 LLM key 失效)
      data: {"type": "done"}                             ← 结束标志

    前端用 EventSource 或手动解析 chunked response 消费。
    """

    def event_stream():
        # 注意: StreamingResponse 一旦开始返回, HTTP 状态码已是 200 发出去了,
        # 没法再改成 500。所以流中途出错(如 LLM key 失效/余额不足)只能靠
        # 推一个 error 事件告诉前端, 不能靠 HTTP 状态码。这就是流式接口错误处理的特殊之处。
        try:
            # 1. 先推 sources(前端一收到就能显示"参考来源加载中")
            sources = retrieve_sources(req.question)
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

            # 2. 流式推 LLM 输出的每个 token
            for piece in chat_stream(req.question):
                yield f"data: {json.dumps({'type': 'token', 'text': piece}, ensure_ascii=False)}\n\n"
        except Exception as e:
            # LLM API key 失效 / 余额不足 / Ollama 没启动 等都会走到这里
            # 把异常转成友好的中文提示推给前端, 而不是让流无声中断
            msg = _friendly_error(e)
            yield f"data: {json.dumps({'type': 'error', 'message': msg}, ensure_ascii=False)}\n\n"

        # 3. 结束标志(不管成功还是出错, 都推 done, 前端好停 loading)
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",   # 禁止缓存 SSE 响应
            "X-Accel-Buffering": "no",     # 禁用 nginx 缓冲(生产反代必加)
        },
    )


@router.delete(
    "/knowledge",
    dependencies=[Depends(verify_key)],
    tags=["知识库"],
)
def clear_knowledge():
    """清空整个知识库(调试用, 生产环境通常关掉这个接口)"""
    deleted = clear()
    return {"message": "已清空", "deleted_chunks": deleted}
