# VeriLens · 基于多智能体的图文失实信息检测系统（V5.1）

> *A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation*

---

## 一、系统简介与 V5.1 核心特性

本系统面向网络传播中隐蔽性极强的 **“图文不符 / 脱离语境（Out-of-Context, OOC）”** 失实信息（如旧图新用、异地事件嫁接、主体张冠李戴），实现了一套免微调、轻量化、可解释的 **“共享上下文 + 顺序主流程 + 双通道跨模态单轮反馈闭环”** 多智能体协同检测框架。

**V5.1 迭代核心升级**：
1. **200 条官方 NewsCLIPpings 测试池与 3,500 条六重防泄漏知识库**：
   - 基于官方 **NewsCLIPpings（Merged/Balanced）** 真实新闻原图构建 200 条 1:1 均衡测试池（保留前 60 条基准样例，固定随机种子均匀无偏新增 140 条，覆盖全部 4 类官方错配子集 `semantics_clip_text_text`、`person_sbert_text_text`、`scene_resnet_place`、`semantics_clip_text_image`）；
   - 重建 **3,500 条 VisualNews 训练集 RAG 知识库**，升级 `audit_anti_leakage()` 至六重防泄漏核验（前缀 ID、原始数字 ID、全部 12,090 个官方 val/test ID、归一化图像路径及 Jaccard≥0.70 近重复句全部 **0 重叠**），SQLite 冷启动峰值内存 **354.4 MB**（稳定低于 Render 512 MB 容器红线）。
2. **统一 `deepseek-flash` 默认配置 + Google AI Studio 免费层兼容**：
   - 论文归档实测与系统默认配置统一为 OpenAI 兼容节点 **`deepseek-flash`**，同时内置 **Google AI Studio 免费层（`gemini-3.5-flash-lite`）**、阿里云百炼、OpenAI、SiliconFlow、OpenRouter 与本地 Ollama/vLLM 快捷预设，支持一键切换、连通性测试与持久化；
   - 针对 Google AI Studio Gemini 3.5+ OpenAI 兼容层自动补全 `/v1beta/openai`、剔除已废弃的 `temperature` 采样参数并规范化 `/models` 列表前缀，同时修复仲裁解析中 `display_status` 与 `binary_label` 偶发不同步的工程缺陷。
3. **交互式多智能体自由拖放工作台、PDF 核查报告导出与演示级联网检索**：
   - 左侧内置真实 NewsCLIPpings 素材库（支持图片库 / 文本库 / 成对样例 / 自定义上传与关键词筛选），支持自由拖拽图片至 **`1. 视觉理解 Agent`**、拖拽配文至 **`2. 文本抽取 Agent`** 跨样本混搭；
   - 实时 SSE 驱动的节点式流水线画布、三维一致性核验矩阵、证据编号高亮联动、单模型 vs 多智能体同屏对照、**结构化中文 PDF 核查报告一键导出（`/api/v1/history/{id}/export-pdf`）**、**演示级实时联网证据检索开关（默认关闭以确保离线评测严格防泄漏）** 及论文三线表 Markdown 一键导出。

---

## 二、V5.0 真实 NewsCLIPpings 150 条均衡集五组实测结果

在统一基座模型 **`deepseek-flash`**、**3,500 条六重防泄漏 VisualNews 知识库**（余弦相似度阈值 `0.24`）上，对 200 条均衡测试池开展全量五组配对控制实测（因中转站 API 余额耗尽于第 156/200 条停止，不挑样本、直接以最大连续 1:1 均衡前缀 **`NC_TEST_001`–`NC_TEST_150`（75 OOC + 75 Pristine，共 150 条）** 归档，原始数据留档于 `backend/data/archive/live_benchmark_v5_150samples.json`，详细分析见 [`docs/LIVE_MLLM_BENCHMARK_REPORT.md`](docs/LIVE_MLLM_BENCHMARK_REPORT.md)）：

| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | TP / TN / FP / FN | Hit@5 (%) | 补检触发 (%) | 证据不足 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **本文多智能体方案 V5.0** | **4-Agent + 3.5K RAG + 双通道单轮反馈** | **80.67** | 83.82 | **76.00** | **80.62** | 57 / 64 / 11 / 18 | **100.0** | **26.0** | **0.00** | **支持** |
| 消融组 3：去单轮补检反馈 | w/o Feedback Loop | 80.00 | 85.71 | 72.00 | 79.87 | 54 / 66 / 9 / 21 | 100.0 | 0.0 | 0.00 | 支持 |
| 消融组 2：去分步拆解 | w/o Decomposition | 84.67 | 89.39 | 78.67 | 84.61 | 59 / 68 / 7 / 16 | 97.3 | 0.0 | 2.67 | 无 |
| 消融组 1：去外部 RAG | w/o RAG | 82.67 | 87.69 | 76.00 | 82.59 | 57 / 67 / 8 / 18 | 0.0 | 0.0 | 100.00 | 无 |
| **核心基线：同基座单模型直判** | **Single-Model Direct (`deepseek-flash`)** | **84.67** | **94.83** | 73.33 | **84.47** | 55 / 72 / 3 / 20 | **0.0**<sup>\*</sup> | **0.0** | **100.00** | **无** |

> <sup>\*</sup> 注：消融组 1（w/o RAG）与核心基线（Single-Model Direct）按架构定义未接入外部 RAG 知识库，故 Hit@5 恒为 `0.0%`（设计使然，并非检索失效）。
>
> **关键实验结论（如实分析）**：
> 1. **召回率与可解释性优势**：在 150 条均衡集上，多智能体方案达到 **76.00% Recall**（高于单模型直判的 **73.33%**，+2.67%）与 **100.0% 外部证据命中率（Hit@5）**，全程输出结构化三维核验矩阵与档案溯源；相比去反馈消融组（Recall 72.00% / Macro-F1 79.87%），双通道单轮反馈闭环在 **26.0%** 的疑难样本上触发像素复核与视觉补检，实现 **Recall +4.00%、Macro-F1 +0.75%** 的稳定正向增益。
> 2. **完整版整体 Acc/F1 低于单模型基线的根因（FP=11 vs FP=3）**：扩大样本至 150 条后真实暴露了“盲视视觉信息瓶颈”——第 1 轮盲视解析在不看配文时偶发低把握名人误认或小字 OCR 误读（占 11 例误报中的 9 例），而纯文本仲裁节点无法直接回看原图，且单向门控仅复核首轮判“一致”的样本、未对首轮判“失实”样本回查原图，导致误报高于同时看图看文的单模型直判。该实证发现直接指明了后续“禁止低把握盲视猜名 + 双向像素复核门控”的架构迭代方向。

---

## 三、项目目录结构

```text
ooc-detector/
├── Dockerfile                             # 多阶段单容器构建（Vue 3 + FastAPI + FAISS）
├── docker-compose.yml                     # 一键拉起 VeriLens + MySQL 8.0
├── render.yaml                            # Render 免费云服务 Blueprint 部署配置
├── docs/
│   └── LIVE_MLLM_BENCHMARK_REPORT.md      # V5.0 真实 NewsCLIPpings 150条五组实测与归因报告
├── backend/
│   ├── requirements.txt                   # Python 依赖清单
│   ├── .env.example                       # 环境变量配置模板（默认 deepseek-flash）
│   ├── sql/init_mysql.sql                 # MySQL 8.0 建表脚本
│   ├── app/
│   │   ├── main.py                        # FastAPI V5.0 主入口（含前端 SPA 挂载）
│   │   ├── config.py                      # 运行时配置与数据库持久化管理
│   │   ├── database.py                    # SQLAlchemy 连接层（优先 MySQL，自动回退 SQLite）
│   │   ├── models.py                      # ORM 数据表定义
│   │   ├── schemas.py                     # Agent JSON 契约与 API 模型
│   │   ├── llm/
│   │   │   └── client.py                  # OpenAI 兼容 MLLM 客户端（思考模型兼容 + JSON 重试）
│   │   ├── rag/
│   │   │   ├── vectorizer.py              # 英文实体加权 + 96维 LSA 混合 FAISS 索引
│   │   │   ├── knowledge_base.py          # 3,500 条六重防同源泄漏 VisualNews 知识库服务
│   │   │   └── web_search.py              # 演示级实时联网 Wikipedia 检索与相关性过滤
│   │   ├── utils/
│   │   │   └── pdf_report.py              # ReportLab 结构化中文 PDF 核查报告导出
│   │   ├── agents/                        # 四类 Agent、双通道编排引擎与配对消融评测引擎
│   │   └── api/                           # 检测、单模型对照、SSE 流、知识库、评测与配置路由
│   ├── data/
│   │   ├── visualnews_kb_train.json       # 3,500 条严格防泄漏 VisualNews 训练集知识库
│   │   ├── newsclippings_eval_subset.json # 200 条官方 NewsCLIPpings 均衡测试池
│   │   ├── newsclippings_val_subset.json  # 20 条官方 NewsCLIPpings 验证子集
│   │   ├── live_benchmark_latest.json     # V5.0 150条真实实测结果快照（供冷启动看板加载）
│   │   ├── archive/                       # V4.0/V4.3/V5.0 原始实验结果留档
│   │   └── newsclippings_images/          # 220 张官方 NewsCLIPpings 真实新闻原图
│   ├── scripts/
│   │   ├── expand_eval_and_kb.py          # 200 条均衡测试池与 3,500 条六重防泄漏 KB 构建脚本
│   │   └── run_live_mllm_benchmark.py     # 真实 MLLM 五组配对消融脚本（支持原子断点续跑）
│   └── tests/
│       └── test_api_and_agents.py         # Pytest V5.0 集成与单测套件
└── frontend/                              # Vue 3 + Vite + Vanilla CSS（交互式多智能体工作台）
    └── src/components/
        ├── DetectionWorkspace.vue         # 自由拖放混搭工作台 + 单模型/多智能体同屏对照
        ├── WorkflowCanvas.vue             # 节点式实时工作流画布与双通道单轮反馈动效
        ├── EvidenceChainPanel.vue         # 三维度核验矩阵与证据编号联动溯源面板
        ├── KnowledgeBaseView.vue          # 3,500 条防泄漏 RAG 知识库与 FAISS 召回调试台
        ├── BenchmarkView.vue              # 150 条五组对比看板、混淆矩阵与论文三线表导出
        ├── HistoryView.vue                # 检测历史归档与证据链一键回放
        └── SettingsModal.vue              # OpenAI 兼容 API 节点（默认 deepseek-flash）与参数配置
```

---

## 四、快速启动与部署

### 方式 A：Render 一键免费部署
仓库已配置 `Dockerfile` 与 `render.yaml`。推送至 `main` 分支后触发部署；如需线上默认直连 `deepseek-flash` 或其他 OpenAI 兼容 MLLM API，请在 Render 控制台 **Environment** 面板中设置环境变量（或进入页面右上角「模型配置」填写，切勿将密钥提交至仓库）：
- `MLLM_API_BASE=https://api.micuapi.ai/v1`
- `MLLM_API_KEY=your-api-key`
- `MLLM_VISION_MODEL=deepseek-flash`
- `MLLM_TEXT_MODEL=deepseek-flash`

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

# 运行真实 MLLM 五组配对对比与消融实验（支持原子断点缓存）
python3 scripts/run_live_mllm_benchmark.py --samples 150 --threshold 0.24 --concurrency 8 --cache-namespace v5_200

# 运行后端集成测试
pytest -v
```
