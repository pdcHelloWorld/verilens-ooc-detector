<template>
  <div class="panel workflow-panel">
    <div class="panel-header">
      <h2 class="panel-title">
        <GitBranch :size="16" />
        <span>多智能体协同工作流</span>
      </h2>
      <div class="wf-header-meta">
        <span v-if="feedbackBanner" class="badge badge-warn">
          <RefreshCw :size="11" />
          已触发单轮补检反馈
        </span>
        <span class="badge badge-neutral">
          {{ isRunning ? '流水线执行中...' : hasResult ? `总耗时 ${totalLatencyMs} ms` : '待启动' }}
        </span>
      </div>
    </div>

    <div class="workflow-viewport">
      <!-- Flow Graph Container -->
      <div class="dag-stage">
        <!-- Row 1: Visual Agent & Text Agent (Sequential handoff in SharedContext) -->
        <div class="dag-row-two">
          <!-- Node 1: Visual Agent -->
          <button
            type="button"
            class="agent-node"
            :class="[statusClass(nodes.visual_agent.status), { selected: selectedNode === 'visual_agent' }]"
            @click="selectedNode = 'visual_agent'"
          >
            <div class="node-top">
              <div class="node-icon node-icon-visual"><Eye :size="15" /></div>
              <div class="node-meta">
                <div class="node-name">1. 视觉理解 Agent</div>
                <div class="node-sub">客观画面解析 · JSON约束</div>
              </div>
              <span class="node-status-dot" :class="nodes.visual_agent.status"></span>
            </div>
            <div class="node-desc">{{ nodes.visual_agent.summary }}</div>
            <div class="node-foot">
              <span>{{ statusLabel(nodes.visual_agent.status) }}</span>
              <span v-if="nodes.visual_agent.latencyMs" class="mono">{{ nodes.visual_agent.latencyMs }}ms</span>
            </div>
          </button>

          <!-- Connector 1 -> 2 -->
          <div class="h-connector">
            <svg width="36" height="24" viewBox="0 0 36 24">
              <line
                x1="0"
                y1="12"
                x2="28"
                y2="12"
                :stroke="edgeColor(nodes.visual_agent.status, nodes.text_agent.status)"
                stroke-width="2"
                :class="{ 'animate-dash': nodes.text_agent.status === 'running' }"
              />
              <polygon
                points="26,7 35,12 26,17"
                :fill="edgeColor(nodes.visual_agent.status, nodes.text_agent.status)"
              />
            </svg>
          </div>

          <!-- Node 2: Text Agent -->
          <button
            type="button"
            class="agent-node"
            :class="[statusClass(nodes.text_agent.status), { selected: selectedNode === 'text_agent' }]"
            @click="selectedNode = 'text_agent'"
          >
            <div class="node-top">
              <div class="node-icon node-icon-text"><FileText :size="15" /></div>
              <div class="node-meta">
                <div class="node-name">2. 文本抽取 Agent</div>
                <div class="node-sub">要素拆解 · 生成检索Query</div>
              </div>
              <span class="node-status-dot" :class="nodes.text_agent.status"></span>
            </div>
            <div class="node-desc">{{ nodes.text_agent.summary }}</div>
            <div class="node-foot">
              <span>{{ statusLabel(nodes.text_agent.status) }}</span>
              <span v-if="nodes.text_agent.latencyMs" class="mono">{{ nodes.text_agent.latencyMs }}ms</span>
            </div>
          </button>
        </div>

        <!-- Down Connector 2 -> 3 -->
        <div class="v-connector">
          <svg width="260" height="32" viewBox="0 0 260 32">
            <path
              d="M 195 0 C 195 16, 130 10, 130 24"
              fill="none"
              :stroke="edgeColor(nodes.text_agent.status, nodes.retrieval_agent.status)"
              stroke-width="2"
              :class="{ 'animate-dash': nodes.retrieval_agent.status === 'running' }"
            />
            <polygon
              points="125,22 130,31 135,22"
              :fill="edgeColor(nodes.text_agent.status, nodes.retrieval_agent.status)"
            />
          </svg>
        </div>

        <!-- Row 2 & 3 with Feedback Loop Rail -->
        <div class="feedback-wrapper">
          <div class="center-stack">
            <!-- Node 3: Retrieval Agent -->
            <button
              type="button"
              class="agent-node agent-node-wide"
              :class="[statusClass(nodes.retrieval_agent.status), { selected: selectedNode === 'retrieval_agent' }]"
              @click="selectedNode = 'retrieval_agent'"
            >
              <div class="node-top">
                <div class="node-icon node-icon-rag"><Database :size="15" /></div>
                <div class="node-meta">
                  <div class="node-name">
                    3. 证据检索 Agent（FAISS RAG）
                    <span v-if="nodes.retrieval_agent.round > 1" class="badge badge-warn" style="margin-left: 6px">
                      第 2 轮补检
                    </span>
                  </div>
                  <div class="node-sub">防泄漏文本向量库 · 余弦相似度 Top-5 召回与阈值过滤</div>
                </div>
                <span class="node-status-dot" :class="nodes.retrieval_agent.status"></span>
              </div>
              <div class="node-desc">{{ nodes.retrieval_agent.summary }}</div>
              <div class="node-foot">
                <span>{{ statusLabel(nodes.retrieval_agent.status) }}</span>
                <span v-if="nodes.retrieval_agent.latencyMs" class="mono">{{ nodes.retrieval_agent.latencyMs }}ms</span>
              </div>
            </button>

            <!-- Down Connector 3 -> 4 -->
            <div class="v-connector-sm">
              <svg width="40" height="28" viewBox="0 0 40 28">
                <line
                  x1="20"
                  y1="0"
                  x2="20"
                  y2="20"
                  :stroke="edgeColor(nodes.retrieval_agent.status, nodes.arbitration_agent.status)"
                  stroke-width="2"
                  :class="{ 'animate-dash': nodes.arbitration_agent.status === 'running' }"
                />
                <polygon
                  points="15,18 20,27 25,18"
                  :fill="edgeColor(nodes.retrieval_agent.status, nodes.arbitration_agent.status)"
                />
              </svg>
            </div>

            <!-- Node 4: Arbitration Agent -->
            <button
              type="button"
              class="agent-node agent-node-wide"
              :class="[statusClass(nodes.arbitration_agent.status), { selected: selectedNode === 'arbitration_agent' }]"
              @click="selectedNode = 'arbitration_agent'"
            >
              <div class="node-top">
                <div class="node-icon node-icon-arb"><Scale :size="15" /></div>
                <div class="node-meta">
                  <div class="node-name">4. 仲裁 Agent（三维度交叉核验）</div>
                  <div class="node-sub">主体 / 时空 / 事件逻辑 · 证据编号绑定 · 保守兜底</div>
                </div>
                <span class="node-status-dot" :class="nodes.arbitration_agent.status"></span>
              </div>
              <div class="node-desc">{{ nodes.arbitration_agent.summary }}</div>
              <div class="node-foot">
                <span>{{ statusLabel(nodes.arbitration_agent.status) }}</span>
                <span v-if="nodes.arbitration_agent.latencyMs" class="mono">{{ nodes.arbitration_agent.latencyMs }}ms</span>
              </div>
            </button>
          </div>

          <!-- Right-side Conditional Feedback Loop SVG -->
          <div class="feedback-rail" :class="{ active: feedbackTriggered }">
            <svg width="70" height="176" viewBox="0 0 70 176">
              <path
                d="M 4 146 C 56 146, 56 28, 12 28"
                fill="none"
                :stroke="feedbackTriggered ? '#d97706' : '#cbd5e1'"
                :stroke-width="feedbackTriggered ? 2.4 : 1.5"
                :stroke-dasharray="feedbackTriggered ? '6 5' : '4 4'"
                :class="{ 'animate-dash': feedbackTriggered && isRunning }"
              />
              <polygon
                points="14,23 4,28 14,33"
                :fill="feedbackTriggered ? '#d97706' : '#cbd5e1'"
              />
            </svg>
            <div class="feedback-label" :class="{ active: feedbackTriggered }">
              <RefreshCw :size="10" />
              <span>{{ feedbackTriggered ? '单轮补检' : '补检环' }}</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Feedback Event Notice -->
      <div v-if="feedbackBanner" class="feedback-callout">
        <RefreshCw :size="14" />
        <div>
          <strong>单轮补检反馈分支已执行：</strong>
          <span>{{ feedbackBanner }}</span>
        </div>
      </div>

      <!-- Click-to-Inspect Node Output Drawer -->
      <div class="inspector-card">
        <div class="inspector-header">
          <div class="inspector-title">
            <Code2 :size="14" />
            <span>节点中间输出检查器 · {{ nodeTitleMap[selectedNode] }}</span>
          </div>
          <button
            v-if="selectedOutput"
            type="button"
            class="btn btn-sm"
            @click="showRawJson = !showRawJson"
          >
            {{ showRawJson ? '结构化视图' : '查看原始 JSON' }}
          </button>
        </div>

        <div v-if="!selectedOutput" class="inspector-empty">
          点击左侧“启动多智能体核查”后，可点击任意 Agent 节点查看其输入输出、Query 改写与 FAISS 余弦相似度得分。
        </div>

        <pre v-else-if="showRawJson" class="json-pre mono">{{ JSON.stringify(selectedOutput, null, 2) }}</pre>

        <div v-else class="inspector-body">
          <!-- Visual Inspector -->
          <template v-if="selectedNode === 'visual_agent'">
            <div class="kv-row">
              <span class="kv-k">画面摘要</span>
              <span class="kv-v">{{ selectedOutput.summary }}</span>
            </div>
            <div class="kv-row">
              <span class="kv-k">识别实体</span>
              <div class="chip-list">
                <span v-for="e in selectedOutput.entities || []" :key="e" class="chip">{{ e }}</span>
              </div>
            </div>
            <div class="kv-row">
              <span class="kv-k">场景 / 地标</span>
              <span class="kv-v">{{ selectedOutput.scene }} · {{ selectedOutput.location_cues }}</span>
            </div>
            <div class="kv-row">
              <span class="kv-k">光照与天气</span>
              <span class="kv-v">{{ selectedOutput.time_weather_cues }}</span>
            </div>
            <div v-if="selectedOutput.ocr_text?.length" class="kv-row">
              <span class="kv-k">画面 OCR</span>
              <div class="chip-list">
                <span v-for="t in selectedOutput.ocr_text" :key="t" class="chip mono">{{ t }}</span>
              </div>
            </div>
          </template>

          <!-- Text Inspector -->
          <template v-else-if="selectedNode === 'text_agent'">
            <div class="kv-row">
              <span class="kv-k">声称时空</span>
              <span class="kv-v">时间：<strong>{{ selectedOutput.claimed_time }}</strong> ｜ 地点：<strong>{{ selectedOutput.claimed_location }}</strong></span>
            </div>
            <div class="kv-row">
              <span class="kv-k">抽取主体</span>
              <div class="chip-list">
                <span v-for="e in selectedOutput.subject_entities || []" :key="e" class="chip">{{ e }}</span>
              </div>
            </div>
            <div class="kv-row">
              <span class="kv-k">首轮检索 Query</span>
              <div class="query-list">
                <div v-for="(q, idx) in selectedOutput.retrieval_queries || []" :key="idx" class="query-item mono">
                  Q{{ idx + 1 }}: {{ q }}
                </div>
              </div>
            </div>
          </template>

          <!-- Retrieval Inspector -->
          <template v-else-if="selectedNode === 'retrieval_agent'">
            <div v-for="rd in selectedOutput.rounds || []" :key="rd.round" class="round-block">
              <div class="round-head">
                <span class="badge" :class="rd.round > 1 ? 'badge-warn' : 'badge-accent'">
                  第 {{ rd.round }} 轮{{ rd.round > 1 ? '（视觉改写补检）' : '（首轮文本检索）' }}
                </span>
                <span class="round-meta mono">
                  阈值 {{ rd.threshold.toFixed(2) }} · 命中 {{ rd.valid_evidences.length }}/{{ rd.top_k_candidates.length }}
                </span>
              </div>
              <div class="query-list" style="margin-bottom: 8px">
                <div v-for="(q, idx) in rd.queries" :key="idx" class="query-item mono">
                  Query {{ idx + 1 }}: {{ q }}
                </div>
              </div>
              <div class="cand-list">
                <div v-for="c in rd.top_k_candidates" :key="`${rd.round}-${c.evidence_id}`" class="cand-row">
                  <span class="badge mono" :class="c.passed_threshold ? 'badge-ok' : 'badge-neutral'">
                    {{ c.evidence_id }}
                  </span>
                  <span class="cand-title">{{ c.title }}</span>
                  <span class="cand-score mono" :class="{ pass: c.passed_threshold }">
                    {{ c.similarity_score.toFixed(3) }}
                  </span>
                </div>
              </div>
            </div>
          </template>

          <!-- Arbitration Inspector -->
          <template v-else-if="selectedNode === 'arbitration_agent'">
            <div class="kv-row">
              <span class="kv-k">最终裁定</span>
              <span class="kv-v">
                <strong>{{ selectedOutput.display_label_zh }}</strong>
                （离线二分类主标签: <span class="mono">{{ selectedOutput.binary_label }}</span>，置信度 {{ Math.round((selectedOutput.confidence || 0) * 100) }}%）
              </span>
            </div>
            <div v-if="selectedOutput.rewritten_queries?.length" class="kv-row">
              <span class="kv-k">改写补检 Query</span>
              <div class="query-list">
                <div v-for="(q, idx) in selectedOutput.rewritten_queries" :key="idx" class="query-item mono">
                  R2-Q{{ idx + 1 }}: {{ q }}
                </div>
              </div>
            </div>
            <div class="kv-row">
              <span class="kv-k">绑定证据编号</span>
              <div class="chip-list">
                <span v-if="!selectedOutput.cited_evidence_ids?.length" class="badge badge-warn">无外部证据（保守模式）</span>
                <span v-for="cid in selectedOutput.cited_evidence_ids || []" :key="cid" class="badge badge-accent mono">
                  [{{ cid }}]
                </span>
              </div>
            </div>
          </template>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import { Code2, Database, Eye, FileText, GitBranch, RefreshCw, Scale } from 'lucide-vue-next'

const props = defineProps({
  nodes: { type: Object, required: true },
  isRunning: { type: Boolean, default: false },
  hasResult: { type: Boolean, default: false },
  totalLatencyMs: { type: Number, default: 0 },
  feedbackTriggered: { type: Boolean, default: false },
  feedbackBanner: { type: String, default: '' },
})

const selectedNode = ref('visual_agent')
const showRawJson = ref(false)

const nodeTitleMap = {
  visual_agent: '视觉理解 Agent',
  text_agent: '文本抽取 Agent',
  retrieval_agent: '证据检索 Agent (RAG)',
  arbitration_agent: '仲裁 Agent',
}

// Auto-focus latest running/completed node while streaming
watch(
  () => [
    props.nodes.visual_agent.status,
    props.nodes.text_agent.status,
    props.nodes.retrieval_agent.status,
    props.nodes.arbitration_agent.status,
  ],
  () => {
    for (const id of ['arbitration_agent', 'retrieval_agent', 'text_agent', 'visual_agent']) {
      if (props.nodes[id].status === 'running') {
        selectedNode.value = id
        return
      }
    }
    if (props.nodes.arbitration_agent.output) {
      selectedNode.value = 'arbitration_agent'
    }
  }
)

const selectedOutput = computed(() => props.nodes[selectedNode.value]?.output || null)

function statusClass(status) {
  return {
    'node-running animate-pulse-node': status === 'running',
    'node-done': status === 'completed',
    'node-warn': status === 'warning',
  }
}

function statusLabel(status) {
  switch (status) {
    case 'running':
      return '执行中...'
    case 'completed':
      return '已完成'
    case 'warning':
      return '阈值未命中 / 保守态'
    default:
      return '等待输入'
  }
}

function edgeColor(fromStatus, toStatus) {
  if (toStatus === 'running') return '#2563eb'
  if (fromStatus === 'completed' || fromStatus === 'warning') return '#059669'
  return '#cbd5e1'
}
</script>

<style scoped>
.workflow-panel {
  overflow: hidden;
}

.wf-header-meta {
  display: flex;
  align-items: center;
  gap: 8px;
}

.workflow-viewport {
  padding: 16px;
  background-color: var(--bg-canvas);
  background-image: radial-gradient(#d1d5db 1px, transparent 1px);
  background-size: 18px 18px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.dag-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
}

.dag-row-two {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  gap: 2px;
}

.h-connector {
  flex-shrink: 0;
  display: flex;
  align-items: center;
}

.v-connector,
.v-connector-sm {
  display: flex;
  justify-content: center;
  width: 100%;
}

.feedback-wrapper {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  position: relative;
}

.center-stack {
  display: flex;
  flex-direction: column;
  align-items: center;
  flex: 1;
  max-width: 386px;
}

.feedback-rail {
  display: flex;
  flex-direction: column;
  align-items: center;
  position: relative;
  margin-left: -2px;
  flex-shrink: 0;
}

.feedback-label {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-36%, -50%);
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  color: var(--text-muted);
  font-size: 10px;
  font-weight: 600;
  padding: 3px 6px;
  border-radius: 6px;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  box-shadow: var(--shadow-xs);
}

.feedback-label.active {
  background: var(--warn-soft);
  border-color: var(--warn-border);
  color: var(--warn);
}

.agent-node {
  width: 100%;
  max-width: 245px;
  text-align: left;
  background: var(--bg-surface);
  border: 1.5px solid var(--border-subtle);
  border-radius: 12px;
  padding: 11px 12px;
  cursor: pointer;
  box-shadow: var(--shadow-sm);
  transition: all 0.16s ease;
}

.agent-node-wide {
  max-width: 440px;
}

.agent-node:hover {
  border-color: var(--border-medium);
  transform: translateY(-1px);
}

.agent-node.selected {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12), var(--shadow-sm);
}

.agent-node.node-running {
  border-color: var(--accent);
}

.agent-node.node-done {
  border-color: #a7f3d0;
}

.agent-node.node-warn {
  border-color: var(--warn-border);
}

.node-top {
  display: flex;
  align-items: center;
  gap: 9px;
}

.node-icon {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.node-icon-visual {
  background: #eff6ff;
  color: #2563eb;
}
.node-icon-text {
  background: #f0fdf4;
  color: #059669;
}
.node-icon-rag {
  background: #fffbeb;
  color: #d97706;
}
.node-icon-arb {
  background: #f1f5f9;
  color: #0f172a;
}

.node-meta {
  flex: 1;
  min-width: 0;
}

.node-name {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--text-primary);
  display: flex;
  align-items: center;
  flex-wrap: wrap;
}

.node-sub {
  font-size: 11px;
  color: var(--text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.node-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #cbd5e1;
  flex-shrink: 0;
}

.node-status-dot.running {
  background: var(--accent);
}
.node-status-dot.completed {
  background: var(--ok);
}
.node-status-dot.warning {
  background: var(--warn);
}

.node-desc {
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.45;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.node-foot {
  margin-top: 8px;
  padding-top: 6px;
  border-top: 1px dashed var(--border-subtle);
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: var(--text-muted);
}

.feedback-callout {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  background: var(--warn-soft);
  border: 1px solid var(--warn-border);
  color: #92400e;
  font-size: 12px;
}

/* Inspector Drawer */
.inspector-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-xs);
  overflow: hidden;
}

.inspector-header {
  padding: 9px 12px;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.inspector-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary);
}

.inspector-empty {
  padding: 18px 14px;
  font-size: 12.5px;
  color: var(--text-muted);
  text-align: center;
}

.inspector-body {
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
  max-height: 280px;
  overflow-y: auto;
}

.kv-row {
  display: grid;
  grid-template-columns: 82px 1fr;
  gap: 8px;
  align-items: start;
  font-size: 12.5px;
}

.kv-k {
  color: var(--text-muted);
  font-weight: 600;
  font-size: 11.5px;
  padding-top: 2px;
}

.kv-v {
  color: var(--text-primary);
}

.chip-list {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.chip {
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 1px 7px;
  font-size: 11.5px;
  color: var(--text-primary);
}

.query-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.query-item {
  background: #f8fafc;
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 11.5px;
  color: var(--text-primary);
}

.round-block {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 9px 10px;
  background: #fcfcfd;
}

.round-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}

.round-meta {
  font-size: 11px;
  color: var(--text-muted);
}

.cand-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.cand-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}

.cand-title {
  flex: 1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--text-secondary);
}

.cand-score {
  font-size: 11.5px;
  color: var(--text-muted);
  font-weight: 600;
}

.cand-score.pass {
  color: var(--ok);
}

.json-pre {
  margin: 0;
  padding: 12px;
  font-size: 11.5px;
  background: #0f172a;
  color: #e2e8f0;
  max-height: 280px;
  overflow: auto;
  line-height: 1.5;
}

@media (max-width: 640px) {
  .dag-row-two {
    flex-direction: column;
    gap: 10px;
  }
  .h-connector {
    transform: rotate(90deg);
  }
  .feedback-rail {
    display: none;
  }
}
</style>
