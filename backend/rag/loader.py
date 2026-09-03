"""文档加载与分块:把文件变成 List[Document](每个是一个 chunk)

支持格式: .pdf / .docx / .md / .txt
分块策略: RecursiveCharacterTextSplitter, chunk_size=300, overlap=50
"""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 分块参数(中文 .md 经验值,实测在 Study-AI 跨文档推理验证过)
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50


def load_file(file_path: str) -> List[Document]:
    """根据文件后缀自动选 loader, 返回未切分的 Document 列表

    PDF 一页 = 一个 Document(pypdf 默认按页切)
    Word/MD/TXT 整个文件 = 一个 Document
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    elif suffix in (".md", ".txt"):
        # encoding="utf-8" 防中文乱码(Windows 默认 gbk 会炸)
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        raise ValueError(f"不支持的文件类型: {suffix} (支持 .pdf/.docx/.md/.txt)")

    docs = loader.load()
    # 给每个 Document 加上文件名元数据, 后续 sources 引用要用
    for d in docs:
        d.metadata["source"] = path.name
    return docs


def load_and_split(file_path: str) -> List[Document]:
    """一站式: 加载 + 分块, 返回 chunk 列表

    显式写 chunk_overlap=50 (RecursiveCharacterTextSplitter 默认 200,
    在 Study-AI 阶段 2 踩过坑: overlap > chunk_size 会 ValueError)
    """
    raw_docs = load_file(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "!", "?", ",", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    return chunks


if __name__ == "__main__":
    # 自测: 直接运行这个文件, 加载本目录下任意一个 .md 看效果
    # python -m backend.rag.loader
    import sys

    if len(sys.argv) < 2:
        print("用法: python -m backend.rag.loader <文件路径>")
        sys.exit(1)

    chunks = load_and_split(sys.argv[1])
    print(f"切出 {len(chunks)} 个 chunks:")
    for i, c in enumerate(chunks[:3]):
        print(f"\n--- chunk {i} (来自 {c.metadata['source']}) ---")
        print(c.page_content[:200])
