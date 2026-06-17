# RAG 知识库问答系统

基于 LangChain + Chroma + FastAPI + Streamlit 的本地化 RAG 系统，支持上传 PDF/MD/TXT 进行多轮问答。

## 快速启动（开发模式）

```bash
# 1. 装依赖
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install -r requirements.txt

# 2. 配置
cp .env.example .env      # 然后编辑填 API Key

# 3. 启动后端
python -m backend.main

# 4. 启动前端(新终端)
streamlit run frontend/app.py
```
