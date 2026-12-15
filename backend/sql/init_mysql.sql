-- 广东工业大学本科毕业设计：基于多智能体的图文失实信息检测系统
-- MySQL 8.0 数据库初始化脚本 (对应论文第4.2.1节 MySQL表设计)

CREATE DATABASE IF NOT EXISTS ooc_detector
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;

USE ooc_detector;

-- 1. 送检检测记录表 (detection_records)
CREATE TABLE IF NOT EXISTS detection_records (
    id VARCHAR(36) PRIMARY KEY COMMENT '检测任务唯一ID (UUID)',
    image_path VARCHAR(512) NOT NULL COMMENT '待检图像存储路径或URL',
    image_hash VARCHAR(64) DEFAULT '' COMMENT '图像SHA-256摘要',
    caption TEXT NOT NULL COMMENT '待检图文配文内容',
    engine_mode VARCHAR(32) NOT NULL DEFAULT 'multi_agent' COMMENT '运行模式: multi_agent / single_model / ablation_*',
    llm_provider VARCHAR(32) NOT NULL DEFAULT 'local_engine' COMMENT '推理模式: live_mllm / local_engine',
    display_status VARCHAR(32) NOT NULL COMMENT '前端三分类展示态: CONSISTENT / INCONSISTENT / INSUFFICIENT_EVIDENCE',
    binary_label TINYINT NOT NULL COMMENT '离线评测二分类主标签: 0=图文一致(Pristine), 1=脱离语境失实(OOC)',
    confidence FLOAT NOT NULL DEFAULT 0.0 COMMENT '仲裁综合置信度 (0~1)',
    insufficient_evidence TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否触发保守模式并标记外部证据不足',
    re_retrieval_triggered TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否触发单轮Query改写补检反馈',
    retrieval_rounds TINYINT NOT NULL DEFAULT 1 COMMENT '实际检索轮次 (1或2)',
    visual_output JSON COMMENT '视觉理解Agent结构化JSON输出',
    text_output JSON COMMENT '文本抽取Agent结构化JSON输出',
    retrieval_output JSON COMMENT '证据检索Agent召回结果与过滤轨迹',
    arbitration_output JSON COMMENT '仲裁Agent三维度判定与证据链JSON',
    evidence_summary TEXT COMMENT '证据链核心结论摘要',
    latency_ms INT NOT NULL DEFAULT 0 COMMENT '端到端总耗时(毫秒)',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '送检创建时间',
    INDEX idx_created_at (created_at),
    INDEX idx_display_status (display_status),
    INDEX idx_binary_label (binary_label)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='图文失实检测任务记录表';

-- 2. 本地防泄漏知识库新闻条目表 (knowledge_articles)
CREATE TABLE IF NOT EXISTS knowledge_articles (
    id VARCHAR(64) PRIMARY KEY COMMENT '证据编号 (如 E001 或 VisualNews article_id)',
    source_dataset VARCHAR(64) NOT NULL DEFAULT 'VisualNews_Train' COMMENT '来源语料集',
    source_image_id VARCHAR(128) DEFAULT '' COMMENT '原始图像ID (用于NewsCLIPpings防同源泄漏校验)',
    data_split VARCHAR(32) NOT NULL DEFAULT 'train' COMMENT '语料划分标记 (严格禁止val/test入库)',
    title VARCHAR(512) NOT NULL COMMENT '新闻标题',
    content TEXT NOT NULL COMMENT '新闻正文/事实摘要',
    publish_date VARCHAR(32) DEFAULT '' COMMENT '事件发生/发布日期',
    location VARCHAR(128) DEFAULT '' COMMENT '事件发生地点',
    entities JSON COMMENT '核心人物/机构/地标实体列表',
    scene_tags JSON COMMENT '视觉场景标签列表',
    source_outlet VARCHAR(128) DEFAULT '' COMMENT '新闻媒体出处',
    source_url VARCHAR(512) DEFAULT '' COMMENT '原始报道链接',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入库时间',
    INDEX idx_split (data_split),
    INDEX idx_source_image_id (source_image_id),
    INDEX idx_publish_date (publish_date)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='防泄漏RAG外部新闻知识库表';

-- 3. 对比与消融实验评测记录表 (benchmark_runs)
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id VARCHAR(36) PRIMARY KEY COMMENT '评测批次ID',
    run_name VARCHAR(128) NOT NULL COMMENT '评测名称',
    dataset_name VARCHAR(128) NOT NULL DEFAULT 'NewsCLIPpings_Merged_Balanced_Mini' COMMENT '评测子集名称',
    sample_count INT NOT NULL DEFAULT 0 COMMENT '评测样本总数',
    similarity_threshold FLOAT NOT NULL DEFAULT 0.32 COMMENT 'RAG相似度过滤阈值',
    anti_leakage_verified TINYINT(1) NOT NULL DEFAULT 1 COMMENT '是否通过ID防泄漏核查',
    metrics_json JSON NOT NULL COMMENT '各方案(多智能体/单模型/三组消融)指标对比JSON',
    case_studies_json JSON COMMENT '典型案例多方案证据链对比JSON',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '评测完成时间',
    INDEX idx_benchmark_created (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='离线对比与消融实验记录表';

-- 4. 系统配置表 (system_settings)
CREATE TABLE IF NOT EXISTS system_settings (
    setting_key VARCHAR(64) PRIMARY KEY COMMENT '配置键名',
    setting_value TEXT NOT NULL COMMENT '配置值(JSON或字符串)',
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间'
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='系统运行时参数配置表';
