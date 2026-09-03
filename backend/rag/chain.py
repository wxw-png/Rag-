"""LCEL 检索 + 生成链:整个 RAG 系统的核心

调用 chat("年假多少天?") 内部流程:
    1. retriever: 把问题向量化 → Chroma 查 top-k → 返回 List[Document]
    2. format_docs: 把 Documents 拼成一段 context 文本
    3. prompt: 把 context + question 填进模板
    4. llm: DeepSeek 生成回答
    5. 返回 {"answer": "...", "sources": [chunk 内容列表]}
"""
from typing import Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from backend.config import API_KEY, BASE_URL, MODEL
from backend.rag.vectorstore import get_vectorstore


# ===== 检索 top-k 数量(经验值: 3 在小知识库上够用)=====
TOP_K = 3

# ===== RAG 经典 Prompt(防幻觉: 没找到就说不知道)=====
PROMPT_TEMPLATE = """你是一个严谨的知识库问答助手。请只基于以下【参考资料】回答用户问题。
如果资料中没有相关信息, 直接说"根据现有资料无法回答", 绝对不要编造。

【参考资料】
{context}

【用户问题】
{question}

【回答】"""


# ===== 模块级单例:chain 只构建一次, 全局共用 =====
_chain = None


def _format_docs(docs) -> str:
    """把检索到的 Document 列表拼成一段文本

    格式: 每个 chunk 前面加 [来源: 文件名] 标记,
          一是给 LLM 看明白多个独立来源, 二是面试时能讲清楚 sources 来自哪
    """
    return "\n\n".join(
        f"[来源: {d.metadata.get('source', '未知')}]\n{d.page_content}"
        for d in docs
    )


def get_chain():
    """构建 LCEL 链(懒加载 + 单例)

    链结构:
        输入: {"question": "..."}
              ↓ RunnableParallel 并行准备 context 和 question
        ┌─────────────────────┬──────────────────┐
        │ context             │ question         │
        │ = retriever         │ = passthrough    │
        │   | format_docs     │   (原样透传)       │
        └─────────────────────┴──────────────────┘
              ↓ 两个结果合并成 dict
        prompt 模板填充(把 context 和 question 塞进去)
              ↓
        ChatOpenAI 生成
              ↓
        StrOutputParser 取出 .content 字符串
              ↓
        输出: "员工满一年享有10天年假..."
    """
    global _chain
    if _chain is not None:
        return _chain

    # 1. retriever: 从 vectorstore 拿到检索器
    vs = get_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": TOP_K})

    # 2. prompt 模板
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # 3. LLM(用 OpenAI 兼容接口调 DeepSeek)
    #    temperature=0 → 防幻觉, 让模型严格基于资料回答
    llm = ChatOpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL,
        temperature=0,
    )

    # 4. 拼 LCEL 链(核心!)
    _chain = (
        RunnableParallel(
            context=retriever | _format_docs,    # 检索后立即格式化
            question=RunnablePassthrough(),       # question 原样透传
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return _chain


def retrieve_sources(question: str):
    """单独跑一次检索, 拿到 sources(chat 和 chat_stream 都要用)

    抽出来是为了避免重复代码。返回 List[dict], 每个 dict 包含 source 和 content。
    """
    vs = get_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": TOP_K})
    docs = retriever.invoke(question)
    return [
        {
            "source": d.metadata.get("source", "未知"),
            "content": d.page_content,
        }
        for d in docs
    ]


def chat_stream(question: str):
    """流式问答:每次 yield 一段 token 文本

    返回一个生成器 (generator), 调用方 for 循环遍历。
    sources 不由这个函数返回, 由调用方(routes.py)在流开始前先调 retrieve_sources 拿。

    使用示例:
        for text_piece in chat_stream("年假多少天?"):
            print(text_piece, end="", flush=True)
    """
    chain = get_chain()
    # LCEL 所有 Runnable 天然支持 .stream(), 内部把 LLM 的 token 流一路传出来
    for text_piece in chain.stream(question):
        yield text_piece


def chat(question: str) -> Dict[str, Any]:
    """对外暴露的问答接口

    返回结构:
        {
            "answer": "员工满一年享有10天年假...",
            "sources": [
                {"source": "年假政策.md", "content": "员工满一年..."},
                ...
            ]
        }
    """
    # 单独跑一次检索拿 sources(LCEL 链只输出最终答案, 中间 docs 用完即弃)
    sources = retrieve_sources(question)

    # 跑完整链(检索 + 生成)
    chain = get_chain()
    answer = chain.invoke(question)

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    # 自测:
    #   python -m backend.rag.chain "你的问题"          → 非流式
    #   python -m backend.rag.chain "你的问题" --stream → 流式
    import sys

    args = [a for a in sys.argv[1:] if a != "--stream"]
    stream_mode = "--stream" in sys.argv
    q = args[0] if args else "我最喜欢的运动是什么?"

    print(f"❓ 问题: {q}\n")

    if stream_mode:
        print("💬 答案(流式):")
        for piece in chat_stream(q):
            print(piece, end="", flush=True)
        print("\n")
        print("📚 参考来源:")
        for i, s in enumerate(retrieve_sources(q), 1):
            print(f"  {i}. [{s['source']}] {s['content'][:80]}...")
    else:
        result = chat(q)
        print(f"💬 答案:\n{result['answer']}\n")
        print(f"📚 参考来源({len(result['sources'])} 个):")
        for i, s in enumerate(result["sources"], 1):
            print(f"  {i}. [{s['source']}] {s['content'][:80]}...")
