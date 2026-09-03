"""Streamlit 前端(Day 3 版):上传文档 + 流式问答 UI

Day 3 相比 Day 2 的变化:
  - 问答改用 /chat/stream + st.write_stream, 打字机逐字显示
  - SSE 流解析(sse_stream), 支持 sources / token / error / done 四种事件
  - 友好错误处理: 后端推 error 事件 → 前端红字提示, 不再半截断流

启动: streamlit run frontend/app.py
默认端口: 8501
"""
import json
import os

import streamlit as st
import requests

# ============ 后端 API 地址(支持环境变量覆盖)============
# 本地开发: 没设 API_BASE → 默认 http://localhost:8765(直连宿主进程)
# Docker  : compose 注入 API_BASE=http://backend:8765(走服务名 DNS)
DEFAULT_API_BASE = os.environ.get("API_BASE", "http://localhost:8765")


# ============ 消费后端 SSE 流式接口(Day 3 核心)============
def sse_stream(api_base, api_key, question, sources_box):
    """向 /chat/stream 发请求, 逐行解析 SSE, 把答案 token 一段段 yield 出去。

    这是"打字机效果"的前端一半(后端那一半在 routes.py 的 /chat/stream)。

    关键点:
      - stream=True: requests 不等整包响应, 边收边处理(否则流式白搭)
      - iter_lines: 按行读, SSE 每条消息是 "data: {...}" 一行 + 一个空行
      - sources 不 yield, 而是塞进 sources_box(调用方传进来的 list),
        因为 st.write_stream 只显示 yield 出来的文本, sources 要等流结束后单独展示

    SSE 事件类型(和后端 routes.py 约定一致):
      {"type": "sources", "sources": [...]}  → 存进 sources_box
      {"type": "token",   "text": "员"}       → yield 出去逐字显示
      {"type": "error",   "message": "..."}   → 抛异常, 交给外层友好提示
      {"type": "done"}                        → 结束, 跳出循环
    """
    with requests.post(
        f"{api_base}/chat/stream",
        headers={"X-Api-Key": api_key},
        json={"question": question},
        stream=True,        # ← 关键: 开启流式接收
        timeout=120,
    ) as resp:
        resp.raise_for_status()          # 非 2xx 直接抛异常, 交给调用方 try/except
        resp.encoding = "utf-8"          # text/event-stream 不带 charset, 手动指定防中文乱码
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:             # SSE 事件之间的空行, 跳过
                continue
            if not raw_line.startswith("data: "):
                continue
            payload = json.loads(raw_line[len("data: "):])  # 去掉 "data: " 前缀再解析 JSON
            etype = payload.get("type")
            if etype == "sources":
                sources_box.extend(payload.get("sources", []))
            elif etype == "token":
                yield payload["text"]    # ← 这一 yield 就是打字机的"一个字"
            elif etype == "error":
                # 后端流中途出错(如 LLM key 失效), 推来的 error 事件
                # 抛出去让 st.write_stream 外层的 try/except 接住并友好显示
                raise RuntimeError(payload.get("message", "未知错误"))
            elif etype == "done":
                break


def render_sources(sources):
    """把引用源渲染成可折叠面板(历史消息和新回答共用, 避免重复代码)"""
    if not sources:
        return
    with st.expander(f"📚 参考来源 ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**{i}. [{s['source']}]**")
            st.text(s["content"][:300] + ("..." if len(s["content"]) > 300 else ""))


# ============ 页面基本配置 ============
st.set_page_config(page_title="RAG 知识库", page_icon="📚", layout="wide")
st.title("📚 RAG 知识库问答系统")


# ============ 侧边栏:配置 + 状态 ============
with st.sidebar:
    st.header("⚙️ 配置")
    API_BASE = st.text_input("API 地址", DEFAULT_API_BASE)
    API_KEY = st.text_input("API Key", "change-me-in-prod", type="password")

    st.divider()
    st.header("📊 知识库状态")

    # 刷新按钮: 调 /health 拿当前 chunk 数
    if st.button("🔄 刷新状态", use_container_width=True):
        try:
            r = requests.get(f"{API_BASE}/health", timeout=5)
            st.session_state.doc_count = r.json().get("doc_count", 0)
            st.success("已刷新")
        except Exception as e:
            st.error(f"刷新失败: {e}")

    # 显示当前 chunk 数(首次进入页面也展示)
    if "doc_count" not in st.session_state:
        try:
            r = requests.get(f"{API_BASE}/health", timeout=5)
            st.session_state.doc_count = r.json().get("doc_count", 0)
        except Exception:
            st.session_state.doc_count = "?"

    st.metric("当前 chunk 数", st.session_state.doc_count)

    # 清空知识库按钮(危险操作, 二次确认)
    st.divider()
    with st.expander("⚠️ 危险操作"):
        if st.button("🗑️ 清空知识库", use_container_width=True, type="primary"):
            try:
                r = requests.delete(
                    f"{API_BASE}/knowledge",
                    headers={"X-Api-Key": API_KEY},
                    timeout=10,
                )
                if r.status_code == 200:
                    st.success(f"已清空 {r.json()['deleted_chunks']} chunks")
                    st.session_state.doc_count = 0
                    # 清空聊天历史
                    st.session_state.messages = []
                else:
                    st.error(f"失败: {r.json()}")
            except Exception as e:
                st.error(f"失败: {e}")


# ============ 主区域:上传 + 问答 两栏布局 ============
col_upload, col_chat = st.columns([1, 2])


# ============ 左栏:上传文档 ============
with col_upload:
    st.header("📤 上传文档")

    uploaded_file = st.file_uploader(
        "选择 PDF / Word / Markdown / TXT",
        type=["pdf", "docx", "md", "txt"],
    )

    if uploaded_file is not None:
        if st.button("📥 上传入库", use_container_width=True):
            with st.spinner(f"正在处理 {uploaded_file.name}..."):
                try:
                    # multipart/form-data: 用 files 参数, 不是 data
                    # 元组格式: (filename, file_content, content_type)
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    }
                    r = requests.post(
                        f"{API_BASE}/upload",
                        headers={"X-Api-Key": API_KEY},
                        files=files,
                        timeout=120,  # 入库慢, 给足时间
                    )
                    if r.status_code == 200:
                        data = r.json()
                        st.success(
                            f"✅ {data['filename']} 入库成功\n\n"
                            f"本次新增: {data['chunks']} chunks\n\n"
                            f"库总数: {data['total_chunks']} chunks"
                        )
                        st.session_state.doc_count = data["total_chunks"]
                    else:
                        st.error(f"❌ 入库失败: {r.json()}")
                except Exception as e:
                    st.error(f"❌ 网络错误: {e}")


# ============ 右栏:问答 ============
with col_chat:
    st.header("💬 问答")

    # 初始化聊天历史(Streamlit session_state 跨重跑保持状态)
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # 展示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # 如果是 assistant 回答, 展示参考来源(复用 render_sources)
            if msg.get("sources"):
                render_sources(msg["sources"])

    # 用户输入框(Streamlit 1.40+ 推荐用法)
    if prompt := st.chat_input("输入你的问题, 比如:入职 4 年年假多少天?"):
        # 1. 把用户消息加进历史并展示
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 2. 调后端 /chat/stream 流式拿答案(Day 3: 打字机效果)
        with st.chat_message("assistant"):
            sources_box = []   # 用来接住流里推来的 sources(sse_stream 会往里 extend)
            try:
                # st.write_stream: Streamlit 1.31+ 原生支持,
                # 传入一个生成器, 它会边迭代边逐字渲染, 结束后返回拼好的完整文本。
                # 这一行同时做了两件事: 打字机显示 + 收集完整答案存历史。
                answer = st.write_stream(
                    sse_stream(API_BASE, API_KEY, prompt, sources_box)
                )

                # 流结束后, sources_box 已被填好, 展示引用源
                render_sources(sources_box)

                # 3. 加入历史(下次重跑页面时能回显)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources_box,
                })
            except Exception as e:
                err_msg = f"❌ 出错了: {e}"
                st.error(err_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err_msg,
                })
