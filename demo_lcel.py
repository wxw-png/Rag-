"""LCEL 极简教学示例:不用 Chroma / 不用 LLM, 只用假数据帮你看清每一步

跑法: python demo_lcel.py
"""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
)


# ================================================================
# 假的"检索器":模拟从知识库里查 3 条相关资料
# 真实代码里, retriever 是 Chroma 的 as_retriever(), 走向量搜索
# ================================================================
def fake_retriever(question: str) -> list:
    print(f"  [retriever] 输入: {question!r}")
    fake_docs = [
        "员工满一年享有 10 天年假",
        "满三年享有 15 天年假",
        "满五年享有 20 天年假",
    ]
    print(f"  [retriever] 输出: {fake_docs}")
    return fake_docs


# ================================================================
# 格式化器:把 doc 列表拼成一段 context 文本
# ================================================================
def format_docs(docs: list) -> str:
    print(f"  [format_docs] 输入: {docs}")
    result = "\n".join(f"- {d}" for d in docs)
    print(f"  [format_docs] 输出:\n{result}")
    return result


# ================================================================
# 假的"LLM":真实是 ChatOpenAI, 这里直接把 prompt 字符串拼出来当"答案"
# ================================================================
def fake_llm(prompt_value) -> str:
    print(f"  [fake_llm] 输入(ChatPromptValue): {prompt_value!r}")
    answer = "员工满一年享有 10 天年假, 满三年 15 天, 满五年 20 天。"
    print(f"  [fake_llm] 输出: {answer}")
    return answer


# ================================================================
# 拼 Prompt 模板
# ================================================================
PROMPT = ChatPromptTemplate.from_template(
    """基于以下资料回答问题:
资料:
{context}

问题: {question}
"""
)


# ================================================================
# 组装 LCEL 链
# ================================================================
chain = (
    RunnableParallel(
        context=RunnableLambda(fake_retriever) | RunnableLambda(format_docs),
        question=RunnablePassthrough(),
    )
    | PROMPT
    | RunnableLambda(fake_llm)
)


# ================================================================
# 跑一遍, 观察数据形状变化
# ================================================================
if __name__ == "__main__":
    question = "年假多少天?"

    print("=" * 60)
    print(f"链输入: {question!r} (str)")
    print("=" * 60)

    result = chain.invoke(question)

    print("=" * 60)
    print(f"链最终输出: {result!r} (str)")
    print("=" * 60)
