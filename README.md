# RAG 知识库问答系统

基于 LangChain + Chroma + FastAPI + Streamlit 的本地化 RAG(检索增强生成)系统。
支持上传 PDF / Markdown / TXT 文档,基于文档内容进行多轮问答,答案带引用来源、流式输出,并通过 RAGAS 做量化评估。

> 一个从 0 到 1 的完整 RAG 工程:检索链路、前后端分离、容器化部署、量化评估全链路打通。

---

## ✨ 核心特性

- **文档问答**:上传 PDF/MD/TXT → 自动分块 → 向量化入库 → 基于语义检索回答
- **答案可溯源**:每个回答附带引用的文档片段,杜绝"不知道从哪来的答案"
- **流式输出**:SSE 打字机效果,首 token 延迟低,体验接近 ChatGPT
- **防幻觉**:库外问题正确拒答(实测拒答率 100%),不编造资料里没有的内容
- **前后端分离**:FastAPI 后端 + Streamlit 前端,各自独立部署
- **一键容器化**:`docker-compose up` 起全套服务
- **量化评估**:RAGAS 四指标 + 自定义拒答率,用数据证明系统质量

---

## 🏗️ 系统架构

```
┌─────────────┐         ┌──────────────────────────────────────┐
│  Streamlit  │  HTTP   │            FastAPI 后端                │
│   前端 UI   │ ──────> │  ┌────────────────────────────────┐  │
│  :8501      │  SSE    │  │  RAG Chain (LCEL)              │  │
└─────────────┘ <────── │  │  检索 → 拼 Prompt → LLM 生成   │  │
                        │  └───────┬─────────────┬──────────┘  │
                        │          │             │             │
                        │    ┌─────▼─────┐  ┌────▼─────────┐  │
                        │    │  Chroma   │  │  DeepSeek    │  │
                        │    │  向量库   │  │  LLM (云)    │  │
                        │    └─────┬─────┘  └──────────────┘  │
                        │          │                          │
                        │    ┌─────▼──────────┐               │
                        │    │ Ollama bge-m3  │               │
                        │    │ Embedding(本地)│               │
                        │    └────────────────┘               │
                        └──────────────────────────────────────┘
```

**数据流**:文档上传 → `RecursiveCharacterTextSplitter` 分块 → bge-m3 向量化 → Chroma 持久化
**问答流**:用户提问 → 向量检索 top-k → 拼接上下文 Prompt → DeepSeek 生成 → SSE 流式返回 + 引用来源

---

## 🛠️ 技术栈

| 层 | 技术 | 说明 |
|----|------|------|
| 前端 | Streamlit | 快速构建交互 UI,SSE 流式渲染 |
| 后端 | FastAPI | 异步 API,SSE 流式接口,API Key 鉴权 |
| RAG 框架 | LangChain (LCEL) | 用表达式语言编排检索+生成链 |
| 向量库 | Chroma | 本地持久化,支持增删按来源过滤 |
| Embedding | Ollama + bge-m3 | 本地运行,中文语义检索效果好,零 API 成本 |
| LLM | DeepSeek | OpenAI 兼容接口,中文强,成本低 |
| 评估 | RAGAS | 四指标量化 RAG 质量 |
| 部署 | Docker Compose | 前后端分离容器化 |

<!-- PLACEHOLDER_REST -->

---

## 📊 评估结果(RAGAS)

用 21 条评估问题(覆盖单点检索 / 跨条件推理 / 数字准确性 / 库外防幻觉 / 语义模糊 5 类场景),
以 DeepSeek 为裁判 LLM、bge-m3 为 embedding,跑 RAGAS 四指标 + 自定义拒答率。

### 指标含义

| 指标 | 衡量什么 | 环节 |
|------|---------|------|
| faithfulness | 答案有没有幻觉(每个事实能否在检索内容中找到出处) | 生成 |
| answer_relevancy | 答案是否切题、不跑偏 | 生成 |
| context_precision | 检索回来的片段是否都有用(精度) | 检索 |
| context_recall | 该找到的信息是否都找到了(召回) | 检索 |
| 拒答率(自定义) | 库外问题能否正确回答"无法回答" | 防幻觉 |

### baseline vs 优化对比(chunk_size 实验)

| 指标 | baseline (chunk_size=300) | 优化 (chunk_size=100) | 变化 |
|------|:---:|:---:|:---:|
| faithfulness | 0.9643 | **0.9808** | ↑ +0.017 |
| answer_relevancy | 0.9295 | **0.9341** | ↑ +0.005 |
| context_precision | **0.9706** | 0.9363 | ↓ -0.034 |
| context_recall | 1.0000 | 1.0000 | — |
| 库外拒答率 | 100% | 100% | — |

**结论**:把 chunk_size 从 300 调到 100,单个片段更聚焦,**生成质量(忠实度/相关性)上升**,
代价是检索精度略降(片段变多,top-k 里更容易混入边缘块)。这是典型的
**precision-recall / 生成-检索权衡**——综合看忠实度提升(防幻觉)比精度损失更重要,故 chunk_size=100 更优。

> 评估脚本见 [eval/](eval/):`run_eval.py`(主评估)、`run_chunk_experiment.py`(chunk_size 对比)、`eval_dataset.py`(评估集)。

---

## 🚀 快速启动

### 方式一:开发模式(本地进程)

```bash
# 1. 装依赖
python -m venv .venv
.venv\Scripts\activate          # Windows;macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. 装本地 embedding(需先装 Ollama)
ollama pull bge-m3

# 3. 配置
cp .env.example .env            # 编辑填入 DeepSeek API Key

# 4. 放入示例文档并向量化入库
cp examples/*.md data/docs/     # 仓库自带测试文档(员工手册等)
python quick_ingest.py          # 扫描 data/docs/ 全部入库

# 5. 启动后端
python -m backend.main          # http://localhost:8765

# 6. 启动前端(新终端)
streamlit run frontend/app.py   # http://localhost:8501
```

### 方式二:Docker 一键部署

```bash
cp .env.example .env            # 填入 API Key
docker-compose up -d            # 起前后端两个容器
# 前端 http://localhost:8501,后端 http://localhost:8765
```

> Docker 部署下,前端通过服务名 `backend:8765` 访问后端,容器通过 `host.docker.internal` 访问宿主机上的 Ollama,Chroma 数据挂载到宿主 `./data` 持久化。

---

## 🧪 跑评估

```bash
# baseline 评估(chunk_size=300)
python -m eval.run_eval --tag baseline

# chunk_size 对比实验
python -m eval.run_chunk_experiment

# 结果输出到 eval/results/*.json
```

---

## 📁 项目结构

```
rag-knowledge-qa/
├── backend/              FastAPI 后端
│   ├── main.py           应用入口
│   ├── api/routes.py     上传 / 问答 / 流式接口
│   ├── rag/              RAG 核心(loader / vectorstore / chain)
│   ├── auth.py           API Key 鉴权
│   └── config.py         配置
├── frontend/app.py       Streamlit UI
├── eval/                 RAGAS 评估
│   ├── eval_dataset.py   21 条评估集
│   ├── run_eval.py       主评估脚本
│   └── run_chunk_experiment.py  chunk_size 对比
├── examples/             示例文档(拷到 data/docs/ 即可入库)
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
└── requirements.txt
```

---

## ⚠️ 说明

- LLM 用 DeepSeek(OpenAI 兼容),需自备 API Key;Embedding 用本地 Ollama,零成本
- RAGAS 评估时,`answer_relevancy` 因 DeepSeek 仅支持 `n=1`,已将 `strictness` 调为 1 适配
- 评估分数基于测试语料(员工手册),换语料需重建向量库并重跑评估

