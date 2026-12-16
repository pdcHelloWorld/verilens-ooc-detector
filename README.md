# VeriLens · 基于多智能体的图文失实信息检测系统（V2.0）

> *A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation*

---

## 一、系统简介与 V2.0 核心特性

本系统面向网络传播中隐蔽性极强的 **“图文不符 / 脱离语境（Out-of-Context, OOC）”** 失实信息（如旧图新用、异地事件嫁接、主体张冠李戴），实现了一套免微调、轻量化、可解释的 **“共享上下文 + 顺序主流程 + 单轮证据补检反馈”** 多智能体协同检测框架：

1. **四类专业化 Agent 协同流水线**
   - **视觉理解 Agent (`VisualAgent`)**：严格限定客观解析画面人物主体、场景地标、画面文字（OCR）与时空线索，隔离配文干扰以缓解单模型视觉联想幻觉；内置 JSON 格式约束与最多 2 次自动重试，并原生适配思考型多模态模型（`reasoning_content` 兼容）。
   - **文本抽取 Agent (`TextAgent`)**：基于少样本（Few-Shot）提示拆解配文中的主体、声称时间、声称地点与核心声明，保留中英文专有名词生成 2～3 条简明检索 Query。
   - **证据检索 Agent (`RetrievalAgent` / Hybrid FAISS RAG)**：采用 **词法稀疏特征 + 128 维语义 LSA（FAISS `IndexFlatIP` 精确余弦相似度）** 混合检索，召回 Top-5 候选并按可调阈值过滤噪声。
   - **仲裁 Agent (`ArbitrationAgent` + 单轮补检反馈)**：从 **主体一致性 / 时空一致性 / 事件逻辑一致性** 三维度交叉核验；若首轮未命中高于阈值的有效证据，自动结合视觉特征改写 Query 发起最多 **1 轮补充检索**；仍无有效依据时切换 **保守模式** 标记“外部证据不足”，输出 **“判定结论 → 引用证据编号 → 推理步骤”** 完整可溯源证据链。

2. **真实 NewsCLIPpings + VisualNews 防同源泄漏数据集（V2.0 新增）**
   - 内置从官方 **NewsCLIPpings（Merged/Balanced）** 与 **VisualNews** 抽样构建的轻量级防泄漏基准子集：包含 **60 条 1:1 均衡测试集**（30 图文一致 + 30 脱离语境失实）与 **20 条验证调优集**，全部附带真实新闻原图（共 80 张，仅 1.4 MB）。
   - 本地 RAG 知识库内置 **1,200 条真实 VisualNews 训练集新闻档案 + 30 条中文演示案例（共 1,230 条）**，建库时按文章 ID 与图像 ID 严格剔除验证集与测试集关联条目，自动审计确保 **0 重叠（零数据泄漏）**。

3. **自定义 OpenAI 兼容 API 节点**
   - Web 界面右上角「模型配置」支持自由填写任意 **OpenAI 兼容 Base URL、API Key、视觉模型与文本模型**，内置多套主流兼容节点快捷预设，支持一键拉取远端 `/models` 列表、实时连通性测试与数据库持久化。
   - 同时保留 **免 API Key 的本地智能引擎模式**，无需外部密钥即可离线完整体验工作流。

4. **类 Coze/Dify 交互工作台与答辩演示功能（V2.0 增强）**
   - **单模型直判 vs 多智能体同屏对照**：一键同时运行同基座单模型直判与四类多智能体方案，直观对比黑盒直判与可解释证据链差异。
   - **实时节点式工作流画布**：基于 SSE 实时推送各 Agent 执行耗时、单轮补检反馈动效与可点击 JSON 中间输出检查器。
   - **对比与消融实验看板**：支持 5 组方案（完整多智能体 / 去补检 / 去分步拆解 / 去 RAG / 同基座单模型直判）实测对比、混淆矩阵（TP/FP/FN/TN）可视化与 **论文三线表 Markdown 一键导出**。

---

## 二、真实 NewsCLIPpings 实测结果（V2.0）

在 20 条 1:1 均衡官方 **NewsCLIPpings（Merged/Balanced）真实原图** + **1,230 条严格防泄漏 VisualNews 知识库**上，使用同一基座模型（`deepseek-flash`）完成 5 组方案公平对比（完整案例见 [`docs/LIVE_MLLM_BENCHMARK_REPORT.md`](docs/LIVE_MLLM_BENCHMARK_REPORT.md)）：

| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | Hit@5 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **本文多智能体方案（完整版）** | 4-Agent + RAG + 单轮补检 | **80.00** | **100.00** | **60.00** | **79.17** | 100.0 | 支持 |
| 消融组 3：去单轮补检反馈 | w/o Feedback Loop | 80.00 | 100.00 | 60.00 | 79.17 | 100.0 | 支持 |
| 消融组 2：去分步拆解 | w/o Decomposition | 75.00 | 100.00 | 50.00 | 73.33 | 100.0 | 无 |
| 消融组 1：去外部 RAG | w/o RAG | 75.00 | 100.00 | 50.00 | 73.33 | 0.0 | 无 |
| **核心基线：同基座单模型直判** | Single-Model Direct | **70.00** | 100.00 | 40.00 | **67.03** | 0.0 | 无 |

---

## 三、项目目录结构

```text
ooc-detector/
├── Dockerfile                             # 多阶段单容器构建（前端 + FastAPI + FAISS）
├── docker-compose.yml                     # 一键拉起 VeriLens + MySQL 8.0
├── render.yaml                            # Render 免费云服务一键 Blueprint 配置
├── docs/
│   ├── BENCHMARK_REPORT.md                # 本地对照组评测报告
│   └── LIVE_MLLM_BENCHMARK_REPORT.md      # 真实 NewsCLIPpings + MLLM 五组实测报告
├── backend/
│   ├── requirements.txt                   # Python 依赖清单
│   ├── .env.example                       # 环境变量配置模板
│   ├── sql/init_mysql.sql                 # MySQL 8.0 建表脚本
│   ├── app/
│   │   ├── main.py                        # FastAPI 主入口（含静态媒体与前端 SPA 挂载）
│   │   ├── config.py                      # 运行时配置与数据库持久化管理
│   │   ├── database.py                    # SQLAlchemy 连接层（优先 MySQL，自动降级 SQLite）
│   │   ├── models.py                      # ORM 数据表定义
│   │   ├── schemas.py                     # 强类型 Agent I/O JSON 契约与 API 模型
│   │   ├── llm/
│   │   │   ├── client.py                  # OpenAI 兼容 MLLM 客户端（思考模型兼容 + JSON 重试）
│   │   │   └── simulator.py               # 免 API Key 本地推理与交叉核验引擎
│   │   ├── rag/
│   │   │   ├── vectorizer.py              # V2.0 中英双语混合特征 + 128维 LSA FAISS 索引
│   │   │   └── knowledge_base.py          # 防同源泄漏知识库与 Top-K 召回过滤服务
│   │   ├── agents/                        # 四类 Agent、编排引擎与五组评测引擎
│   │   └── api/                           # 检测、同屏对比、SSE 流、知识库、评测与配置路由
│   ├── data/
│   │   ├── knowledge_base.json            # 30 条中文核查知识档案
│   │   ├── visualnews_kb_train.json       # 1,200 条严格防泄漏 VisualNews 训练集知识库
│   │   ├── newsclippings_eval_subset.json # 60 条真实 NewsCLIPpings 测试子集
│   │   ├── newsclippings_val_subset.json  # 20 条真实 NewsCLIPpings 验证子集
│   │   ├── newsclippings_images/          # 80 张官方 NewsCLIPpings 真实新闻原图
│   │   ├── demo_samples.json              # 6 个中文全流程演示样例
│   │   └── sample_images/                 # 6 张中文演示实景图
│   ├── scripts/
│   │   ├── curate_newsclippings_subset.py # NewsCLIPpings + VisualNews 防泄漏子集构建脚本
│   │   ├── build_anti_leakage_kb.py       # 大规模 VisualNews 防泄漏建库与 ID 核查脚本
│   │   ├── run_live_mllm_benchmark.py     # 真实 MLLM 五组对比消融脚本（支持断点续跑缓存）
│   │   └── run_benchmark.py               # 本地快速对比评测脚本
│   └── tests/
│       └── test_api_and_agents.py         # Pytest 端到端集成测试
└── frontend/                              # Vue 3 + Vite + Vanilla CSS（类 Coze/Dify 工作台）
    └── src/components/
        ├── DetectionWorkspace.vue         # 三栏送检工作台 + 单模型/多智能体同屏对照
        ├── WorkflowCanvas.vue             # 节点式实时工作流画布与单轮补检反馈动效
        ├── EvidenceChainPanel.vue         # 三维度核验矩阵与证据编号联动溯源面板
        ├── KnowledgeBaseView.vue          # 防泄漏 RAG 知识库与 FAISS 召回调试台
        ├── BenchmarkView.vue              # 五组对比看板、混淆矩阵与论文三线表导出
        ├── HistoryView.vue                # 检测历史归档与证据链一键回放
        └── SettingsModal.vue              # 自定义 OpenAI 兼容 API 节点与 RAG 参数配置
```

---

## 四、快速启动与部署指南

### 方式 A：Render 一键免费部署（推荐）
仓库已包含 `Dockerfile` 与 `render.yaml`。在 Render 导入本仓库后自动构建上线；如需默认启用自定义 MLLM API，可在 Render 控制台 **Environment** 面板中安全配置以下环境变量（切勿将密钥写入仓库代码）：
- `LLM_MODE=live_mllm`
- `MLLM_API_BASE=https://your-openai-compatible-endpoint/v1`
- `MLLM_API_KEY=your-api-key`
- `MLLM_VISION_MODEL=...` / `MLLM_TEXT_MODEL=...`

### 方式 B：Docker Compose 本地 / 云服务器一键部署（含 MySQL 8.0）
```bash
docker compose up -d --build
```
启动后访问 `http://127.0.0.1:8000`。

### 方式 C：本地源码运行
```bash
# 1. 初始化数据库（如未安装 MySQL，后端会自动平滑回退至 SQLite）
mysql -u root -p < backend/sql/init_mysql.sql

# 2. 启动后端（自动挂载前端生产包）
cd backend
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. （可选）前端热更新开发模式
cd ../frontend
npm install
npm run dev
```

---

## 五、离线评测与测试命令

```bash
cd backend

# 1. 防同源泄漏校验
python3 scripts/build_anti_leakage_kb.py

# 2. 运行真实 MLLM API 五组对比与消融实验（带断点缓存，可选 10/20/40/60 条）
python3 scripts/run_live_mllm_benchmark.py --samples 20 --threshold 0.28

# 3. 运行后端集成测试
pytest -v
```
