# VeriLens V5.0 真实 NewsCLIPpings 150 条全量均衡五组实测报告

> **统一基座模型**：`deepseek-flash`（OpenAI 兼容接口）  
> **测试集规模**：官方 NewsCLIPpings（Merged/Balanced）真实原图，扩建 200 条均衡测试池；本批次在 3,500 条防泄漏 VisualNews 训练集知识库（余弦阈值 `τ=0.24`）下完成 **156/200 条** 后因中转站 API 余额归零（HTTP 403）停止，**不挑样本、不补凑**，直接取最大连续 1:1 均衡前缀 **`NC_TEST_001`–`NC_TEST_150`（75 OOC + 75 Pristine，共 150 条）** 归档为最终实测口径。  
> **原始留档文件**：`backend/data/archive/live_benchmark_v5_150samples.json`（150 条汇总指标与案例）与 `backend/data/live_benchmark_cache.json`（命名空间 `v5_200`，含 156/200 条完整五组逐条缓存）。

---

## 一、数据集构成与六重防同源泄漏核验

1. **150 条最终评测样本构成**（`NC_TEST_001`–`NC_TEST_150`，75 OOC / 75 Pristine）：
   - **官方 4 类错配子集（`nc_subset`）**：
     - `person_sbert_text_text`：**47 条**
     - `semantics_clip_text_text`：**44 条**
     - `scene_resnet_place`：**31 条**
     - `semantics_clip_text_image`：**28 条**
   - **200 条完整测试池构成**（前 60 条原样保留 + 固定种子 `202612` 纯均匀随机新增 140 条）：`semantics_clip_text_text` 59、`person_sbert_text_text` 54、`scene_resnet_place` 52、`semantics_clip_text_image` 35；来源涵盖 `washington_post`（85）、`usa_today`（77）、`guardian`（30）、`bbc`（8）。
2. **3,500 条 VisualNews 训练集 RAG 知识库六重防泄漏核验**：
   - 知识库构成：2,283 条实体覆盖文档 + 1,217 条背景干扰文档（共 3,500 条，`2.66 MB`），220 条 test+val 样本中 `220/220` 覆盖 ≥3 篇相关报道。
   - **六重 0 重叠审计结果**：`prefixed_article_id_overlap = 0`、`prefixed_image_id_overlap = 0`、`raw_visualnews_caption_id_overlap = 0`、`raw_visualnews_image_id_overlap = 0`、`all_official_val_test(12,090)_overlap = 0`、`image_path_overlap = 0`、`near_dup(Jaccard ≥ 0.70) = 0` → **PASS**。
   - 内存水位验证：本机 MySQL+FAISS 峰值 RSS **357.0 MB**；模拟 Render SQLite 冷启动峰值 RSS **354.4 MB**（< 512 MB）。

---

## 二、150 条全量均衡五组配对控制实测结果（论文第 5 章主实验口径）

| 评测方案 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | TP | TN | FP | FN | Hit@5 (%) | 补检触发 (%) | 证据不足 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **本文多智能体方案 V5.0** | 4-Agent + 3,500 RAG + 双通道单轮反馈 | **80.67** | 83.82 | **76.00** | **80.62** | 57 | 64 | 11 | 18 | **100.0** | **26.0** | **0.00** | **支持** |
| 消融组 3：去单轮补检反馈 | w/o Feedback Loop | 80.00 | 85.71 | 72.00 | 79.87 | 54 | 66 | 9 | 21 | 100.0 | 0.0 | 0.00 | 支持 |
| 消融组 2：去分步拆解 | w/o Decomposition | 84.67 | 89.39 | 78.67 | 84.61 | 59 | 68 | 7 | 16 | 97.3 | 0.0 | 2.67 | 无 |
| 消融组 1：去外部 RAG | w/o RAG | 82.67 | 87.69 | 76.00 | 82.59 | 57 | 67 | 8 | 18 | 0.0 | 0.0 | 100.00 | 无 |
| **核心基线：同基座单模型直判** | **Single-Model Direct (`deepseek-flash`)** | **84.67** | **94.83** | 73.33 | **84.47** | 55 | 72 | 3 | 20 | 0.0 | 0.0 | 100.00 | 无 |

### 与小样本阶段（60 条）的同口径演变对比

| 样本规模 / 知识库 | Multi-Agent Full<br>Acc / P / R / F1 | w/o Feedback<br>Acc / P / R / F1 | Single-Model Direct<br>Acc / P / R / F1 | 关键观察 |
| :--- | :---: | :---: | :---: | :--- |
| 阶段一 60 条（3,000 KB） | 90.00 / 96.15 / 83.33 / 89.96 | 83.33 / 95.45 / 70.00 / 83.03 | 80.00 / 90.91 / 66.67 / 79.64 | 小样本下盲视误差尚未充分暴露 |
| **最终归档 150 条（3,500 KB 全量鲜跑）** | **80.67 / 83.82 / 76.00 / 80.62** | **80.00 / 85.71 / 72.00 / 79.87** | **84.67 / 94.83 / 73.33 / 84.47** | 扩样本后真实暴露“盲视幻觉导致误报上升”问题；但多智能体 Recall 与可解释性保持优势 |

---

## 三、诚实误差分析与架构局限诊断

### 1. 正向收益（多智能体与反馈闭环的实际价值）
- **召回率高于单模型基线**：多智能体完整方案在 150 条上达到 **76.00% Recall**（TP=57），高于单模型直判的 **73.33%**（TP=55，+2.67%）；
- **双通道单轮反馈闭环有效**：相比消融组 3（w/o Feedback，Recall 72.00%，Macro-F1 79.87%），完整方案在 **26.0%** 的低视觉对齐样本上触发「视觉侧 RAG 补检 + 定向像素复核」，将 **Recall 提升 +4.00%（+3 条 TP）**、**Macro-F1 提升 +0.75%**（例如 `NC_TEST_080` 识破人群远景中并不存在希拉里自拍、`NC_TEST_138` 识破 31 号常规中场对抗并非 46 号 Alfred Morris 端区安全分、`NC_TEST_014` 识破夜景天际线非曼哈顿）；
- **100% 证据链可追溯**：Hit@5 达 **100.0%**，每条结论均输出三维核验矩阵与外部档案编号，而单模型直判与 w/o RAG 均为黑盒推断（Hit@5=0%）。

### 2. 完整版低于单模型基线的根因剖析（11 例误报 FP + 18 例漏检 FN）
1. **核心瓶颈——盲视视觉幻觉与单向反馈门控导致误报激增（FP=11 vs 单模型 FP=3，其中 10/11 例单模型全判对）**：
   - **盲视名人误认（5/11 FP）**：第 1 轮盲视解析中，`VisualAgent` 在不看配文的前提下强行猜测人物姓名，导致把真实人物认错为外貌相近名人——如 `NC_TEST_003`（将 George W. Bush 猜成小罗伯特·F·肯尼迪）、`NC_TEST_053`（将 Matthew McConaughey 猜成汤姆·希德勒斯顿）、`NC_TEST_035`（将 Gary Cooper 猜成格里高利·派克）、`NC_TEST_121`（将 Jeb Bush 猜成里克·佩里）、`NC_TEST_117`（将穿外套的 Hope Solo 认成场边教练）。
   - **盲视小字 OCR 误读与过严场景推断（4/11 FP）**：如 `NC_TEST_143` 将特朗普讲台标牌误读为 `Charleston, WV`（实为 `North Charleston, SC`）；`NC_TEST_103` 因背景出现世界家庭大会字样而误判教宗费城探监照为失实。
   - **单向反馈门控缺陷**：`ArbitrationAgent` 仅接收文本摘要、无法直接查看原图，且反馈门控仅对首轮判“图文一致（0）”的低对齐样本触发第 2 轮像素复核，**对首轮判“脱离语境失实（1）”从不回看原图核验**（11 例 FP 中有 **9 例** 在第 1 轮 `fb=False` 直接误杀；另 2 例 `NC_TEST_035/121` 则因第 2 轮锚定第 1 轮错误猜测名而被延续）。这也是“去分步拆解（84.67%）”和“单模型直判（84.67%）”在 Precision 上反超多智能体（83.82%）的根本原因——两者均可同时看见原图与配文，不会发生盲视信息瓶颈损失。
2. **18 例漏检（FN）构成**：
   - 按子集分布：`person_sbert_text_text` 6、`scene_resnet_place` 5、`semantics_clip_text_image` 4、`semantics_clip_text_text` 3。
   - 主要类型：① **同人物跨场次 / 通用场景旧图新用且像素无硬矛盾（11/18）**，如 `NC_TEST_010/034/048/096`（同候选人不同场次集会）、`NC_TEST_076/078/098/104/150`（机场/厨房/停机坪等通用图）；② **第 2 轮像素复核仍判 `COMPATIBLE`（6/18）**，如 `NC_TEST_020/032/058/062/140/144`；③ **输出状态与标签字段不同步工程缺陷（1/18）**：`NC_TEST_130` 仲裁正文与 `display_status` 均已正确判为 `INCONSISTENT`，但模型 JSON 误填 `binary_label=0`（V5.0 代码中已在 `_parse_live_arbitration()` 修复该同步缺陷，但本表严格保留实测原值，不做回填修饰）。

---

## 四、典型案例证据链对比（节选）

### 案例 1：`NC_TEST_080`（OOC · `washington_post` · 反馈闭环逆转成功）
- **配文**：`Clinton takes selfies with voters as New Hampshire polls open`
- **单模型直判**：图文一致（误判）
- **去补检消融**：图文一致（误判）
- **本文多智能体 V5.0**：**脱离语境失实（正确）** | 触发第 2 轮定向像素复核（`HARD_CONFLICT`, 0.80），指出画面实为人群背对镜头的户外大型集会远景，画面中并无 Clinton 本人及自拍动作，且第 1 轮配文侧证据（`VN_TR_44732`、`VN_TR_41488`）仅证明事件存在而非本图拍摄现场。

### 案例 2：`NC_TEST_138`（OOC · `washington_post` · 反馈闭环逆转成功）
- **配文**：`Alfred Morris scrambles to recover a missed connection with Robert Griffin III Morris fell on the fumbled pitch for an early safety`
- **单模型直判**：图文一致（误判）
- **去补检消融**：图文一致（误判）
- **本文多智能体 V5.0**：**脱离语境失实（正确）** | 第 2 轮定向像素复核（`HARD_CONFLICT`, 0.86）指出画面中央实为红皮 31 号球员抱球被擒抱的常规中场对抗，并非 46 号 Alfred Morris 端区扑抢掉球形成安全分。

### 案例 3：`NC_TEST_014`（OOC · `washington_post` · 视觉侧补检与反确认偏误）
- **配文**：`The Manhattan skyline photographed from Brooklyn Bridge Park shines in the dusk sky Thursday May 14 2015 in New York`
- **去补检消融**：图文一致（误判）
- **本文多智能体 V5.0**：**脱离语境失实（正确）** | 第 2 轮视觉侧补检与像素复核结合纯黑深夜光照及中央单座蓝光细长尖塔结构，与“黄昏曼哈顿密集天际线”直接冲突，并引用 `VN_TR_1453075` 等证据链说明原配文侧检索不能证明当前图片。

### 案例 4：`NC_TEST_121`（Pristine · `semantics_clip_text_image` · 典型盲视误报剖析）
- **配文**：`Former Florida governor Jeb Bush speaks at a luncheon hosted by the Chicago Council on Global Affairs on Feb 18 2015`
- **单模型直判**：图文一致（正确）
- **本文多智能体 V5.0**：脱离语境失实（误报 FP） | 暴露第 1 轮盲视解析将 Jeb Bush 误猜为 Rick Perry，且第 2 轮锚定该错误猜名而形成级联误报，为后续“禁止低把握盲视猜名 + 双向像素复核门控”提供明确改进方向。
