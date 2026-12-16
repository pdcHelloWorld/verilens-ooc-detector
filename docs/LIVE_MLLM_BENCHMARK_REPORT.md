# NewsCLIPpings 真实实测（deepseek-flash · 20条均衡子集）

- **评测数据集**: `NewsCLIPpings_Merged_Balanced_Real (20 Samples · Anti-Leakage 1:1)`
- **样本统计**: 共 20 条（正样本 OOC=10，负样本 Pristine=10，1:1 均衡）
- **RAG 相似度阈值**: `0.22` (Top-5)
- **防同源泄漏校验**: `PASS (0重叠)` (文章ID交集=0，图像ID交集=0)

## 一、主实验与消融实验指标对比表（二分类主标签口径）

| 方案名称 | 架构配置 | Accuracy (%) | Precision (%) | Recall (%) | Macro-F1 (%) | Hit@5 (%) | 证据不足占比 (%) | 可解释证据链 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 本文多智能体方案（deepseek-flash） | 4-Agent + RAG + 单轮补检 | **80.00** | 100.00 | 60.00 | **79.17** | 100.00 | 75.00 | 支持 |
| 消融组3：去单轮补检反馈 | w/o Feedback Loop | **80.00** | 100.00 | 60.00 | **79.17** | 100.00 | 75.00 | 支持 |
| 消融组2：去分步拆解 | w/o Decomposition | **75.00** | 100.00 | 50.00 | **73.33** | 100.00 | 0.00 | 无 |
| 消融组1：去外部 RAG | w/o RAG | **75.00** | 100.00 | 50.00 | **73.33** | 0.00 | 100.00 | 无 |
| 核心基线：同基座单模型直判（deepseek-flash） | Single-Model Direct | **70.00** | 100.00 | 40.00 | **67.03** | 0.00 | 100.00 | 无 |

## 二、典型案例证据链定性对比

### 案例 `NC_TEST_004` (NewsCLIPpings (guardian · out_of_context))
- **待检配文**: The US president Barack Obama and Israeli prime minister Binyamin Netanyahu at the White House in September 2010
- **真实标签**: 脱离语境失实 (OOC)
- **单模型直判**: 图文一致 (误判) — 图片显示奥巴马在白宫活动现场与人握手，身旁可见内塔尼亚胡及希拉里等官员，场景与2010年9月白宫中东和平会谈相符。配文仅说明奥巴马与内塔尼亚胡在白宫，未与实际画面矛盾，图文一致。
- **去补检消融**: 脱离语境失实 (正确) — 配文称画面为奥巴马与内塔尼亚胡2010年9月在白宫，但画面中与奥巴马握手的是白发男性（更符合穆巴拉克等人物），且检索证据VN_TR_914535显示2010年9月白宫东厅那场多方中东和谈场合的主角是奥巴马、穆巴拉克、阿巴斯、阿卜杜拉二世等，内塔尼亚胡并非握手主体，属人物张冠李戴。
- **本文多智能体**: 脱离语境失实 (正确) | 补检触发=False | 引用证据=['VN_TR_914535']
  - 结论摘要：配文称画面为奥巴马与内塔尼亚胡2010年9月在白宫，但画面中与奥巴马握手的是白发男性（更符合穆巴拉克等人物），且检索证据VN_TR_914535显示2010年9月白宫东厅那场多方中东和谈场合的主角是奥巴马、穆巴拉克、阿巴斯、阿卜杜拉二世等，内塔尼亚胡并非握手主体，属人物张冠李戴。

### 案例 `NC_TEST_016` (NewsCLIPpings (washington_post · out_of_context))
- **待检配文**: DC Public Schools Chancellor Kaya Henderson speaks before the DC Council and the public about her reasons for proposing to close 20 schools at the Wilson Building on Nov 15
- **真实标签**: 脱离语境失实 (OOC)
- **单模型直判**: 图文一致 (误判) — 图中灰白短发、戴眼镜的女性与DC公立学校校长Kaya Henderson形象相符，场景也符合在Wilson Building出席市议会听证会。配文所述事件与画面人物、场合一致，未见明显脱离语境失实。
- **去补检消融**: 脱离语境失实 (正确) — 配文声称画面人物为DC公立学校总校长Kaya Henderson在Wilson Building就关闭20所学校向市议会陈词，但画面实为一名灰白短发、戴细框眼镜的年长女性特写，与Kaya Henderson（案发时期为四十岁上下、深色短发的非裔女性）外貌特征明显不符；唯一召回的外部证据指向另一场无关听证会，无法佐证配文，故判为脱离语境失实。
- **本文多智能体**: 脱离语境失实 (正确) | 补检触发=False | 引用证据=['VN_TR_45168']
  - 结论摘要：配文声称画面人物为DC公立学校总校长Kaya Henderson在Wilson Building就关闭20所学校向市议会陈词，但画面实为一名灰白短发、戴细框眼镜的年长女性特写，与Kaya Henderson（案发时期为四十岁上下、深色短发的非裔女性）外貌特征明显不符；唯一召回的外部证据指向另一场无关听证会，无法佐证配文，故判为脱离语境失实。

### 案例 `NC_TEST_020` (NewsCLIPpings (usa_today · out_of_context))
- **待检配文**: Vanya Shivashankar and Gokul Venkatachalam have been declared cochampions of the 88th Scripps National Spelling Bee
- **真实标签**: 脱离语境失实 (OOC)
- **单模型直判**: 图文一致 (误判) — 配文称两人为第88届Scripps全国拼字比赛共同冠军；图片显示两名参赛者在舞台上庆祝，左侧一人举奖杯，场景与拼字比赛颁奖相符，图文一致。
- **去补检消融**: 脱离语境失实 (正确) — 配文声称的2015年第88届拼字比赛并列冠军为女生Vanya Shivashankar与男生Gokul Venkatachalam，但画面实为两名年轻男性同台竞技庆祝，且检索档案指向2016年（Jairam Hathwar/Nihar Janga）与2014年（Ansun Sujoe/Sriram Hathwar）等其他届次的并列冠军合影，人物身份与届次均不符，属张冠李戴式脱离语境失实。
- **本文多智能体**: 脱离语境失实 (正确) | 补检触发=False | 引用证据=['VN_TR_377763', 'VN_TR_382049', 'VN_TR_356005', 'VN_TR_376211']
  - 结论摘要：配文声称的2015年第88届拼字比赛并列冠军为女生Vanya Shivashankar与男生Gokul Venkatachalam，但画面实为两名年轻男性同台竞技庆祝，且检索档案指向2016年（Jairam Hathwar/Nihar Janga）与2014年（Ansun Sujoe/Sriram Hathwar）等其他届次的并列冠军合影，人物身份与届次均不符，属张冠李戴式脱离语境失实。
