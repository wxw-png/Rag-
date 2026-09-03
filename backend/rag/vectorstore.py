"""Chroma 向量库封装:持久化 + 单例

- 持久化: PersistentClient, 数据落盘到 CHROMA_PATH, 重启不丢
- 单例: 全局共用一个 vectorstore 实例(避免重复打开/关闭文件)
- Embedding: Ollama bge-m3(本地零成本, 中文好)
"""
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from backend.config import CHROMA_PATH, EMBED_MODEL, OLLAMA_BASE_URL


COLLECTION_NAME = "rag_knowledge_qa"


# ===== Embedding 实例(模块级单例)=====
# 注意: OllamaEmbeddings 的 base_url 末尾**不要** /v1
# (OpenAI 兼容才要 /v1, Ollama 原生 API 不要)
# 这是 Study-AI 阶段 1 踩过的坑
_embeddings = OllamaEmbeddings(
    model=EMBED_MODEL,
    base_url=OLLAMA_BASE_URL,
)


# ===== Vectorstore 实例(模块级单例)=====
# Chroma 类自带持久化: persist_directory 指定后, 数据自动落盘到这个目录
# 第一次启动: 目录不存在 → 自动创建空库
# 后续启动: 目录已有数据 → 自动加载之前入库的所有 chunk
_vectorstore: Chroma = None


def get_vectorstore() -> Chroma:
    """拿到全局 Chroma 实例(懒加载, 第一次调用才初始化)"""
    global _vectorstore
    if _vectorstore is None:
        # 确保目录存在(Path.mkdir 自带幂等, 已存在不报错)
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)

        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=_embeddings,
            persist_directory=str(CHROMA_PATH),
        )
    return _vectorstore


def add_documents(chunks: List[Document]) -> int:
    """把 chunks 入库, 返回入库数量

    Chroma 内部自动调 embedding_function 把每个 chunk 转向量再存。
    """
    vs = get_vectorstore()
    vs.add_documents(chunks)
    return len(chunks)


def count() -> int:
    """返回当前库里 chunk 总数(/health 接口用)"""
    vs = get_vectorstore()
    # Chroma 底层 collection 提供 count() 方法
    return vs._collection.count()


def delete_by_source(source: str) -> int:
    """按文件名删除该文件对应的所有 chunk(返回删除数量)

    用于:重复上传同名文件时先清理旧 chunk, 避免向量库膨胀。
    实现:用 Chroma 的 where 过滤按 metadata.source 精确匹配。
    """
    vs = get_vectorstore()
    # Chroma 的 delete 支持 where 过滤器, 按 metadata 精确匹配
    result = vs._collection.get(where={"source": source})
    ids_to_delete = result.get("ids", [])
    if ids_to_delete:
        vs._collection.delete(ids=ids_to_delete)
    return len(ids_to_delete)


def clear() -> int:
    """清空知识库(返回删除数量)

    生产环境通常不直接暴露这个接口, 但开发/调试时方便。
    Day 4 前端"清空知识库"按钮会调它。
    """
    vs = get_vectorstore()
    before = count()
    # 拿到所有 ids 再删除(Chroma 没有 delete_all)
    all_ids = vs._collection.get()["ids"]
    if all_ids:
        vs._collection.delete(ids=all_ids)
    return before


if __name__ == "__main__":
    # 自测: python -m backend.rag.vectorstore
    print(f"当前库里 chunk 数: {count()}")
    print(f"Chroma 路径: {CHROMA_PATH}")
    print(f"Embedding 模型: {EMBED_MODEL} @ {OLLAMA_BASE_URL}")
