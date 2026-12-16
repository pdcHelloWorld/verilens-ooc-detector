# VeriLens · 基于多智能体的图文失实信息检测系统（V4.1）

> *A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation*

---

## 一、系统简介与 V4.1 核心特性

本系统面向网络传播中隐蔽性极强的 **“图文不符 / 脱离语境（Out-of-Context, OOC）”** 失实信息（如旧图新用、异地事件嫁接、主体张冠李戴），实现了一套免微调、轻量化、可解释的 **“共享上下文 + 顺序主流程 + 双通道跨模态单轮反馈闭环”** 多智能体协同检测框架。

**V4.1 / V4.0 迭代核心升级**：
1. **内置智谱 BigModel 免费思考模型方案（V4.1 新增）**：
   - 系统默认节点与首个一键预设内置智谱 BigModel（`https://open.bigmodel.cn/api/paas/v4`），采用同系列免费组合 **`glm-4.6v-flash`（视觉理解）+ `glm-4.7-flash`（文本抽取与多智能体仲裁）**（共用同一 API Key）；
   - 原生适配智谱 `thinking: {"type": "enabled"}` 深度思考参数、`reasoning_content` 提取与 8192 令牌预算，并对纯文本模型误填识图槽位（如 `glm-4.7-flash`）提供自动回退至 `glm-4.6v-flash` 的防呆保护。
2. **双通道跨模态单轮反馈闭环（视觉侧 RAG 补检 + 视觉定向像素复核）**：
   - 首轮（Round 1）采用严格盲视视觉解析 + 配文要素抽取 + 配文侧 RAG 检索 + 首轮仲裁，彻底阻断单模型的联想幻觉与比喻过度解读；
   - 当首轮配文检索为空，或首轮未检出表层冲突但「独立视觉线索与配文证据对齐度 `< 0.20`」且「仲裁置信度 `≤ 0.78`」时，由仲裁 Agent 精准触发单轮双通道反馈（60 条实测触发率 **35.0%**）：一方面基于客观视觉特征改写英文 Query 发起第 2 轮视觉侧补检，另一方面驱动视觉理解 Agent 重看原图像素执行 **定向像素复核（Targeted Pixel Re-Inspection）**，精准揪出隐蔽地标/场馆/人物错位（如 `NC_TEST_014` 曼哈顿夜景错位）。
3. **双向证据角色隔离与反确认偏误裁决（Anti-Confirmation-Bias Arbitration）**：
   - 在仲裁输入中显式标注 `caption_side_round1`（配文侧证据）与 `visual_side_round2`（视觉侧补检证据），明确规定配文侧证据仅证明“配文话题真实存在”而非“当前图片即该事件”，彻底消除 V3.0 中 `w/o RAG` 反超完整版的确认偏误倒挂问题。
4. **60 条全量均衡集配对控制消融实测与 3,000 条防同源泄漏 RAG 知识库**：
   - 全系统完全基于官方 **NewsCLIPpings（Merged/Balanced）** 真实原图（60 条 1:1 均衡测试集）与 **VisualNews** 训练集语料（3,000 条，严格剔除 `val/test` 关联的 12,090 个 ID、图像路径及近重复句）运行，实现 **0 泄漏、100% Hit@5、0.00% 证据不足占比**，峰值内存稳定低于 Render 512MB 免费容器红线。
5. **自定义 OpenAI 兼容 API 与同屏对照工作台**：
   - 支持界面自由配置任意 OpenAI 兼容节点（智谱 BigModel / MicuAPI / 阿里云百炼 / OpenAI / SiliconFlow / OpenRouter / 本地 Ollama），提供 **单模型直判 vs 多智能体同屏对照** 与 **论文三线表 Markdown 一键导出**。

---

## 二、V4.0 真实 NewsCLIPpings 60 条全量五组实测结果

在 **60 条 1:1 均衡官方 NewsCLIPpings（Merged/Balanced）真实新闻原图**（30 Pristine + 30 OOC）+ **3,000 条严格防泄漏 VisualNews 知识库**（相似度阈值 `0.24`）上，使用同一基座模型（`deepseek-flash`）完成 5 组方案配对控制对比与消融实验（完整案例与证据链分析见 [`docs/LIVE_MLLM_BENCHMARK_REPORT.md`](docs/LIVE_MLLM_BENCHMARK_REPORT.md)）：

| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | Hit@5 (%) | 补检触发 (%) | 证据不足 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **本文多智能体方案 V4.0** | **4-Agent + 3K RAG + 双通道单轮反馈** | **83.33** | **100.00** | **66.67** | **82.86** | **100.0** | **35.0** | **0.00** | **支持** |
| 消融组 3：去单轮补检反馈 | w/o Feedback Loop | 81.67 | 100.00 | 63.33 | 81.03 | 100.0 | 0.0 | 0.00 | 支持 |
| 消融组 2：去分步拆解 | w/o Decomposition | 78.33 | 94.74 | 60.00 | 77.58 | 98.3 | 0.0 | 1.67 | 无 |
| 消融组 1：去外部 RAG | w/o RAG | 80.00 | 95.00 | 63.33 | 79.43 | 0.0 | 0.0 | 100.00 | 无 |
| **核心基线：同基座单模型直判** | **Single-Model Direct** | **80.00** | **90.91** | **66.67** | **79.64** | **0.0** | **0.0** | **100.00** | **无** |

> **关键实验结论（可直接用于毕业论文第 5 章）**：
> 1. **整体最优且严格单调**：V4.0 完整多智能体方案在 60 条均衡集上达到 **83.33% Accuracy** 与 **82.86% Macro-F1**，全面领先全部 4 组基线与消融方案；较同基座单模型直判实现 **Accuracy +3.33%、Macro-F1 +3.22%、Precision +9.09%（100.00% vs 90.91%，30/30 真实图文零误报）**，同时提供 100% 可追溯的外部档案证据链。
> 2. **双通道单轮反馈有效提升召回**：相比消融组 3（w/o Feedback Loop），V4.0 在 35.0% 的低视觉对齐疑难样本上触发「RAG 视觉补检 + 像素定向复核」，将 **Accuracy 提升 +1.66%（81.67% → 83.33%）**、**Macro-F1 提升 +1.83%（81.03% → 82.86%）**、**Recall 提升 +3.34%（63.33% → 66.67%）** 且保持 0 误报（如 `NC_TEST_014` 成功揪出非曼哈顿夜景错位）。
> 3. **反确认偏误与分步拆解的必要性**：引入反确认偏误裁决后，完整方案较消融组 1（w/o RAG）反超 **+3.33% Acc / +3.43% F1**；而消融组 2（w/o Decomposition）直接把原始配文检索结果塞给单模型反而跌至 **78.33% Acc / 77.58% F1**，从反面实证了“视觉-文本独立拆解”的架构价值。

---

## 三、项目目录结构

```text
ooc-detector/
├── Dockerfile                             # 多阶段单容器构建（Vue 3 + FastAPI + FAISS）
├── docker-compose.yml                     # 一键拉起 VeriLens + MySQL 8.0
├── render.yaml                            # Render 免费云服务 Blueprint 部署配置
├── docs/
│   └── LIVE_MLLM_BENCHMARK_REPORT.md      # V4.0 真实 NewsCLIPpings 60条五组实测报告
├── backend/
│   ├── requirements.txt                   # Python 依赖清单
│   ├── .env.example                       # 环境变量配置模板
│   ├── sql/init_mysql.sql                 # MySQL 8.0 建表脚本
│   ├── app/
│   │   ├── main.py                        # FastAPI V4.0 主入口（含前端 SPA 挂载）
│   │   ├── config.py                      # 运行时配置与数据库持久化管理
│   │   ├── database.py                    # SQLAlchemy 连接层（优先 MySQL，自动回退 SQLite）
│   │   ├── models.py                      # ORM 数据表定义
│   │   ├── schemas.py                     # Agent JSON 契约与 API 模型
│   │   ├── llm/
│   │   │   ├── client.py                  # OpenAI 兼容 MLLM 客户端（思考模型兼容 + 4096 预算 + JSON 重试）
│   │   │   └── simulator.py               # 免 Key 离线轻量兜底引擎
│   │   ├── rag/
│   │   │   ├── vectorizer.py              # 英文实体加权 + 96维 LSA 混合 FAISS 索引
│   │   │   └── knowledge_base.py          # 防同源泄漏 VisualNews 知识库服务
│   │   ├── agents/                        # 四类 Agent、V4.0 双通道编排引擎与配对消融评测引擎
│   │   └── api/                           # 检测、同屏对比、SSE 流、知识库、评测与配置路由
│   ├── data/
│   │   ├── visualnews_kb_train.json       # 3,000 条严格防泄漏 VisualNews 训练集知识库
│   │   ├── newsclippings_eval_subset.json # 60 条官方 NewsCLIPpings 测试子集
│   │   ├── newsclippings_val_subset.json  # 20 条官方 NewsCLIPpings 验证子集
│   │   ├── live_benchmark_latest.json     # V4.0 60条真实实测结果快照（供冷启动看板加载）
│   │   └── newsclippings_images/          # 80 张官方 NewsCLIPpings 真实新闻原图
│   ├── scripts/
│   │   ├── curate_newsclippings_subset.py # NewsCLIPpings 子集抽样脚本
│   │   ├── build_v3_visualnews_kb.py      # 实体均衡防泄漏 VisualNews 知识库构建脚本
│   │   ├── build_anti_leakage_kb.py       # 通用 VisualNews 防泄漏 ID 核查脚本
│   │   └── run_live_mllm_benchmark.py     # 真实 MLLM 60条五组配对消融脚本（支持断点缓存）
│   └── tests/
│       └── test_api_and_agents.py         # Pytest V4.0 集成与单测套件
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
仓库已配置 `Dockerfile` 与 `render.yaml`。推送至 `main` 分支后在 Render 自动触发部署；如需线上默认直连自定义 MLLM API，请在 Render 控制台 **Environment** 面板中设置环境变量（切勿将密钥提交至仓库）：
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

# 运行 60 条全量真实 MLLM 五组配对对比与消融实验（带断点缓存）
python3 scripts/run_live_mllm_benchmark.py --samples 60 --threshold 0.24 --concurrency 6

# 运行后端集成测试
pytest -v
```
