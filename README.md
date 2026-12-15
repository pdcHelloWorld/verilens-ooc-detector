# VeriLens · 基于多智能体的图文失实信息检测系统（V1.0）


> 英文题目：*A Multi-Agent System for Detecting Image-Text Inconsistency in Misinformation*


---

## 一、系统简介与核心特性

本系统针对网络传播中隐蔽性极强的 **“图文不符 / 脱离语境（Out-of-Context, OOC）”** 失实信息（如旧图新用、异地事件嫁接、主体张冠李戴），实现了开题报告中设计的 **“共享上下文 + 顺序主流程 + 单轮证据补检反馈”** 轻量级多智能体协作框架：

1. **视觉理解 Agent (`VisualAgent`)**：严格限定客观描述人物主体、场景地标、画面文字（OCR）与时空线索，内置 JSON 格式约束及最多 2 次自动解析重试机制。
2. **文本抽取 Agent (`TextAgent`)**：基于少样本（Few-Shot）提示拆解配文中的主体、声称时间、声称地点与核心声明，生成 2～3 条简明检索 Query。
3. **证据检索 Agent (`RetrievalAgent` / FAISS RAG)**：基于防同源泄漏知识库（仅允许 `train` 语料入库，与评测集做严格文章 ID / 图像 ID 零交集校验），采用 FAISS `IndexFlatIP` 余弦相似度召回 Top-5 并按可调阈值过滤噪声。
4. **仲裁 Agent (`ArbitrationAgent` + 单轮补检反馈)**：从 **主体一致性 / 时空一致性 / 事件逻辑一致性** 三维度交叉核验；若首轮未命中高于阈值的有效证据，自动融合视觉特征改写 Query 发起最多 **1 轮补充检索**；若仍无有效依据，则切换 **保守模式** 并标记“外部证据不足”，输出 **“判定结论 → 引用证据编号 → 推理步骤”** 完整可解释证据链。
5. **自定义 OpenAI 兼容 API 节点**：在 Web 界面右上角「模型配置」中支持自由填写任意 **OpenAI 兼容 Base URL、API Key、视觉模型与文本模型**（内置通义千问 DashScope、OpenAI、硅基流动、OpenRouter、DeepSeek、本地 Ollama/vLLM 快捷预设，支持一键拉取远端 `/models` 与连通性测试，并持久化至 MySQL `system_settings` 表）；同时也提供 **免 API Key 的本地智能引擎模式**，开箱即可完整演示。

---

## 二、项目目录结构

```text
ooc-detector/
├── README.md                              # 项目说明与部署手册
├── docs/
│   └── BENCHMARK_REPORT.md                # 自动生成的 5 组方案对比与消融实验报告
├── backend/
│   ├── requirements.txt                   # Python 依赖清单
│   ├── .env.example                       # 环境变量配置模板
│   ├── sql/init_mysql.sql                 # MySQL 8.0 建表脚本（对应论文第4.2.1节）
│   ├── app/
│   │   ├── main.py                        # FastAPI 主入口（含静态媒体与前端 SPA 挂载）
│   │   ├── config.py                      # 运行时配置与 MySQL 持久化管理
│   │   ├── database.py                    # SQLAlchemy 连接层（优先 MySQL，自动回退 SQLite）
│   │   ├── models.py                      # ORM 数据表定义
│   │   ├── schemas.py                     # 强类型 Agent I/O JSON 契约与 API 模型
│   │   ├── llm/
│   │   │   ├── client.py                  # OpenAI 兼容 MLLM 客户端（支持 JSON 重试与 /models 拉取）
│   │   │   └── simulator.py               # 免 API Key 本地推理与交叉核验引擎
│   │   ├── rag/
│   │   │   ├── vectorizer.py              # 中英双语混合特征 + FAISS IndexFlatIP 余弦索引
│   │   │   └── knowledge_base.py          # 防同源泄漏知识库与 Top-K 召回过滤服务
│   │   ├── agents/
│   │   │   ├── context.py                 # SharedContext 共享上下文
│   │   │   ├── visual_agent.py            # 视觉理解 Agent
│   │   │   ├── text_agent.py              # 文本抽取 Agent
│   │   │   ├── retrieval_agent.py         # 证据检索 Agent (RAG)
│   │   │   ├── arbitration_agent.py       # 仲裁 Agent（含单轮补检改写与保守模式）
│   │   │   ├── orchestrator.py            # 轻量异步编排引擎与 SSE 实时事件流
│   │   │   └── single_model.py            # 单模型基线与三组消融评测引擎
│   │   └── api/                           # REST & SSE 接口路由
│   ├── data/
│   │   ├── knowledge_base.json            # 30 条防泄漏训练集新闻事实档案
│   │   ├── eval_dataset.json              # 20 条正负 1:1 均衡 NewsCLIPpings 风格评测集
│   │   ├── demo_samples.json              # 6 个覆盖全流程分支的交互演示样例
│   │   └── sample_images/                 # 6 张新闻纪实风格演示样例图
│   ├── scripts/
│   │   ├── build_anti_leakage_kb.py       # VisualNews + NewsCLIPpings 防泄漏建库与 ID 核查脚本
│   │   └── run_benchmark.py               # 离线 5 组方案对比消融评测脚本
│   └── tests/
│       └── test_api_and_agents.py         # Pytest 端到端集成测试
└── frontend/                              # Vue 3 + Vite + Vanilla CSS（类 Coze/Dify 轻量工作台）
    └── src/components/
        ├── DetectionWorkspace.vue         # 三栏送检与实时核查工作台
        ├── WorkflowCanvas.vue             # 类 Coze/Dify 节点式工作流画布与单轮补检动效
        ├── EvidenceChainPanel.vue         # 三维度核验矩阵与证据编号交互溯源面板
        ├── KnowledgeBaseView.vue          # 防泄漏 RAG 知识库管理与 FAISS 召回调试台
        ├── BenchmarkView.vue              # 5 组方案对比与消融实验可视化看板
        ├── HistoryView.vue                # MySQL 检测记录归档与证据链一键回放
        └── SettingsModal.vue              # 自定义 OpenAI 兼容 API 节点与 RAG 参数配置弹窗
```

---

## 三、快速启动指南

### 1. 数据库初始化（MySQL 8.0）
```bash
mysql -u root -p < backend/sql/init_mysql.sql
```
> 若本地暂未安装 MySQL，后端启动时会自动检测并平滑回退至 SQLite (`backend/data/ooc_detector.db`)，无需额外改代码。

### 2. 启动后端服务（已自动挂载构建好的前端界面）
```bash
cd backend
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
启动后直接访问：`http://127.0.0.1:8000`（API 文档：`http://127.0.0.1:8000/docs`）。

### 3. 前端开发模式（如需热更新调试）
```bash
cd frontend
npm install
npm run dev
```
开发模式访问 `http://127.0.0.1:5173`，Vite 会自动将 `/api` 与 `/static` 代理至 `127.0.0.1:8000`。

---

## 四、自定义 OpenAI 兼容 API 配置方式

点击页面右上角 **「本地智能引擎（免Key）」** 按钮打开配置弹窗：
1. 切换为 **「自定义 OpenAI 兼容 MLLM API」**；
2. 点击任意快捷预设（如通义千问 DashScope、OpenAI、硅基流动、OpenRouter、本地 Ollama）或直接手动填写任意中转站的 **API Base URL**；
3. 填写 **API Key**，可点击 **「拉取远端 /models」** 自动获取模型下拉选项，或手动填写视觉模型（如 `qwen-vl-max` / `gpt-4o`）与文本模型（如 `qwen-plus` / `gpt-4o-mini`）；
4. 点击 **「测试 API 节点连通性」** 验证无误后点击 **「保存并生效」**（自动持久化写入 MySQL `system_settings` 表）。

---

## 五、接入真实 NewsCLIPpings / VisualNews 数据集与离线评测

### 1. 防同源泄漏建库校验
```bash
# 校验当前内置知识库与评测集
python3 backend/scripts/build_anti_leakage_kb.py

# 导入真实 VisualNews 并剔除 NewsCLIPpings val/test 对应 ID
python3 backend/scripts/build_anti_leakage_kb.py \
  --visualnews /path/to/visualnews_data.json \
  --newsclippings-val /path/to/val.json \
  --newsclippings-test /path/to/test.json \
  --output backend/data/visualnews_train_kb.json
```

### 2. 运行离线对比与消融实验（导出论文可用 Markdown 表格）
```bash
cd backend
python3 scripts/run_benchmark.py --threshold 0.22
```

### 3. 运行自动化测试
```bash
cd backend
pytest -v
```
