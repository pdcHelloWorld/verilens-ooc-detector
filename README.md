# VeriLens · 基于多智能体的图文失实信息检测系统（V3.0）

> *A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation*

---

## 一、系统简介与 V3.0 核心特性

本系统面向网络传播中隐蔽性极强的 **“图文不符 / 脱离语境（Out-of-Context, OOC）”** 失实信息（如旧图新用、异地事件嫁接、主体张冠李戴），实现了一套免微调、轻量化、可解释的 **“共享上下文 + 顺序主流程 + 单轮证据补检反馈”** 多智能体协同检测框架。

**V3.0 迭代核心升级**：
1. **100% 纯净官方数据集（VisualNews + NewsCLIPpings）**：彻底移除早期演示合成数据，全系统完全基于官方 **NewsCLIPpings（Merged/Balanced）** 真实新闻原图与 **VisualNews** 训练集语料运行。
2. **3,000 条实体均衡防同源泄漏 RAG 知识库**：从 125 万条 VisualNews 语料中严格剔除 NewsCLIPpings `val/test` 涉及的全部 **12,090 个关联 ID**、对应图像路径及近重复句（Jaccard ≥ 0.70），按实体均衡策略构建 **3,000 条真实训练集新闻档案**（仅 2.34 MB，保证评测集 80/80 样本均有独立背景报道覆盖且零泄漏）。
3. **英文实体加权 + 96 维 LSA 语义混合 FAISS 检索**：加入英文停用词过滤、双词实体词组加权与 96 维语义投影，在 20 条验证集上标定最优相似度阈值 `0.24`（Hit@5 达 100%，Render 512MB 免费容器峰值内存控制在 ~357 MB）。
4. **防泄漏背景佐证仲裁策略**：优化视觉理解与仲裁 Agent 提示词，正确区分“独立背景档案佐证 + 画面逻辑吻合 → 图文一致”与“无外部依据且视觉无法判别 → 保守模式”，将实测误报的「证据不足占比」从 **75.00% 降至 0.00%**。
5. **自定义 OpenAI 兼容 API 与同屏对照工作台**：支持界面自由配置任意 OpenAI 兼容节点（Base URL / API Key / 视觉与文本模型，原生兼容思考型模型 `reasoning_content` 与 JSON 自动重试），支持 **单模型直判 vs 多智能体同屏对照** 与 **论文三线表 Markdown 一键导出**。

---

## 二、V3.0 真实 NewsCLIPpings 五组实测结果

在 20 条 1:1 均衡官方 **NewsCLIPpings（Merged/Balanced）真实原图** + **3,000 条严格防泄漏 VisualNews 知识库**（阈值 `0.24`）上，使用同一基座模型（`deepseek-flash`）完成 5 组方案公平对比（完整案例与证据链分析见 [`docs/LIVE_MLLM_BENCHMARK_REPORT.md`](docs/LIVE_MLLM_BENCHMARK_REPORT.md)）：

| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | Hit@5 (%) | 证据不足占比 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **本文多智能体方案 V3.0** | 4-Agent + 3K RAG + 单轮补检 | **80.00** | **100.00** | **60.00** | **79.17** | **100.0** | **0.00** | 支持 |
| 消融组 3：去单轮补检反馈 | w/o Feedback Loop | 80.00 | 100.00 | 60.00 | 79.17 | 100.0 | 0.00 | 支持 |
| 消融组 2：去分步拆解 | w/o Decomposition | 75.00 | 85.71 | 60.00 | 74.42 | 100.0 | 0.00 | 无 |
| 消融组 1：去外部 RAG | w/o RAG | 85.00 | 100.00 | 70.00 | 84.65 | 0.0 | 100.00 | 无 |
| **核心基线：同基座单模型直判** | Single-Model Direct | **75.00** | 100.00 | 50.00 | **73.33** | 0.0 | 100.00 | 无 |

> **关键发现**：同基座下多智能体方案较单模型直判实现了 **Accuracy +5.00%（75% → 80%）** 与 **Macro-F1 +5.84%（73.33% → 79.17%）** 提升，成功纠偏了单模型在 `NC_TEST_008`（严重的视觉联想幻觉）与 `NC_TEST_020`（拼字比赛跨届人物错位）上的误判，同时在全量 10 条图文一致样本上实现 100% 精准识别且零误报；消融组 1 与完整版对比也真实揭示了“通用背景召回引入轻度确认偏误”的学术现象，为论文讨论提供了扎实实证依据。

---

## 三、项目目录结构

```text
ooc-detector/
├── Dockerfile                             # 多阶段单容器构建（Vue 3 + FastAPI + FAISS）
├── docker-compose.yml                     # 一键拉起 VeriLens + MySQL 8.0
├── render.yaml                            # Render 免费云服务 Blueprint 部署配置
├── docs/
│   └── LIVE_MLLM_BENCHMARK_REPORT.md      # V3.0 真实 NewsCLIPpings 五组实测报告
├── backend/
│   ├── requirements.txt                   # Python 依赖清单
│   ├── .env.example                       # 环境变量配置模板
│   ├── sql/init_mysql.sql                 # MySQL 8.0 建表脚本
│   ├── app/
│   │   ├── main.py                        # FastAPI V3.0 主入口（含前端 SPA 挂载）
│   │   ├── config.py                      # 运行时配置与数据库持久化管理
│   │   ├── database.py                    # SQLAlchemy 连接层（优先 MySQL，自动回退 SQLite）
│   │   ├── models.py                      # ORM 数据表定义
│   │   ├── schemas.py                     # Agent JSON 契约与 API 模型
│   │   ├── llm/
│   │   │   ├── client.py                  # OpenAI 兼容 MLLM 客户端（思考模型兼容 + JSON 重试）
│   │   │   └── simulator.py               # 免 Key 离线轻量兜底引擎
│   │   ├── rag/
│   │   │   ├── vectorizer.py              # V3.0 英文实体加权 + 96维 LSA 混合 FAISS 索引
│   │   │   └── knowledge_base.py          # 防同源泄漏 VisualNews 知识库服务
│   │   ├── agents/                        # 四类 Agent、编排引擎与五组评测引擎
│   │   └── api/                           # 检测、同屏对比、SSE 流、知识库、评测与配置路由
│   ├── data/
│   │   ├── visualnews_kb_train.json       # 3,000 条严格防泄漏 VisualNews 训练集知识库
│   │   ├── newsclippings_eval_subset.json # 60 条官方 NewsCLIPpings 测试子集
│   │   ├── newsclippings_val_subset.json  # 20 条官方 NewsCLIPpings 验证子集
│   │   └── newsclippings_images/          # 80 张官方 NewsCLIPpings 真实新闻原图
│   ├── scripts/
│   │   ├── curate_newsclippings_subset.py # NewsCLIPpings 子集抽样脚本
│   │   ├── build_v3_visualnews_kb.py      # 实体均衡防泄漏 VisualNews 知识库构建脚本
│   │   ├── build_anti_leakage_kb.py       # 通用 VisualNews 防泄漏 ID 核查脚本
│   │   └── run_live_mllm_benchmark.py     # 真实 MLLM 五组对比消融脚本（支持断点缓存）
│   └── tests/
│       └── test_api_and_agents.py         # Pytest V3.0 集成测试
└── frontend/                              # Vue 3 + Vite + Vanilla CSS（类 Coze/Dify 工作台）
    └── src/components/
        ├── DetectionWorkspace.vue         # 三栏送检工作台 + 单模型/多智能体同屏对照
        ├── WorkflowCanvas.vue             # 节点式实时工作流画布与单轮补检反馈动效
        ├── EvidenceChainPanel.vue         # 三维度核验矩阵与证据编号联动溯源面板
        ├── KnowledgeBaseView.vue          # 3,000 条防泄漏 RAG 知识库与 FAISS 召回调试台
        ├── BenchmarkView.vue              # 五组对比看板、混淆矩阵与论文三线表导出
        ├── HistoryView.vue                # 检测历史归档与证据链一键回放
        └── SettingsModal.vue              # 自定义 OpenAI 兼容 API 节点与 RAG 参数配置
```

---

## 四、快速启动与部署

### 方式 A：Render 一键免费部署
仓库已配置 `Dockerfile` 与 `render.yaml`。推送至 `main` 分支后在 Render 触发部署；如需线上默认直连自定义 MLLM API，请在 Render 控制台 **Environment** 面板中设置环境变量（切勿将密钥提交至仓库）：
- `LLM_MODE=live_mllm`
- `MLLM_API_BASE=https://your-openai-compatible-endpoint/v1`
- `MLLM_API_KEY=your-api-key`
- `MLLM_VISION_MODEL=...` / `MLLM_TEXT_MODEL=...`

### 方式 B：Docker Compose 一键部署（含 MySQL 8.0）
```bash
docker compose up -d --build
```

### 方式 C：本地源码运行与评测
```bash
cd backend
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 运行真实 MLLM 五组对比与消融实验（带断点缓存）
python3 scripts/run_live_mllm_benchmark.py --samples 20 --threshold 0.24

# 运行后端集成测试
pytest -v
```
