<template>
  <div class="panel evidence-panel">
    <div class="panel-header">
      <h2 class="panel-title">
        <ShieldCheck :size="16" />
        <span>裁决结论与可解释证据链</span>
      </h2>
      <div v-if="result" class="ev-header-actions" style="display:flex;align-items:center;gap:6px">
        <a
          v-if="result.record_id"
          :href="api.getHistoryPdfExportUrl(result.record_id)"
          download
          class="btn btn-xs"
          title="导出结构化 PDF 核查报告"
        >
          <Download :size="12" />
          导出 PDF
        </a>
        <span class="badge badge-neutral mono">
          Binary={{ result.binary_label }}
        </span>
      </div>
    </div>

    <div class="panel-body">
      <div v-if="!result && !isRunning" class="empty-state">
        <div class="empty-icon"><FileSearch :size="26" /></div>
        <h3>等待图文核查结果</h3>
        <p>
          系统将输出“<strong>判定结论 → 引用证据编号 → 推理步骤</strong>”完整证据链，并从主体、时空与事件逻辑三维度揭示潜在错位冲突。
        </p>
      </div>

      <div v-else-if="isRunning && !result" class="empty-state">
        <div class="empty-icon spinning"><Loader2 :size="26" /></div>
        <h3>多智能体协同核查中...</h3>
        <p>正在依次执行视觉解析、文本要素抽取、FAISS 外部证据检索与三维度交叉仲裁。</p>
      </div>

      <div v-else-if="result" class="chain-content animate-fade-up">
        <!-- Verdict Banner -->
        <div class="verdict-card" :class="verdictClass">
          <div class="verdict-top">
            <div class="verdict-status-wrap">
              <component :is="verdictIcon" :size="20" />
              <div>
                <div class="verdict-title">{{ arb.display_label_zh }}</div>
                <div class="verdict-sub">
                  前端展示态：{{ result.display_status }} · 检索轮次：{{ result.retrieval_rounds }} 轮
                </div>
              </div>
            </div>
            <div class="conf-box">
              <div class="conf-num mono">{{ Math.round((arb.confidence || 0) * 100) }}%</div>
              <div class="conf-label">综合置信度</div>
            </div>
          </div>

          <div class="conf-meter-track">
            <div
              class="conf-meter-fill"
              :style="{ width: `${Math.min(100, Math.max(4, Math.round((arb.confidence || 0) * 100)))}%` }"
            ></div>
          </div>

          <p class="verdict-summary">{{ arb.verdict_summary }}</p>

          <div v-if="arb.conservative_mode_note" class="conservative-note">
            <AlertTriangle :size="14" />
            <span>{{ arb.conservative_mode_note }}</span>
          </div>
        </div>

        <!-- 3-Dimension Matrix -->
        <section class="section-block">
          <div class="section-title">三维度交叉核验（主体 / 时空 / 事件逻辑）</div>
          <div class="dim-list">
            <div v-for="d in arb.dimensions || []" :key="d.dimension" class="dim-card">
              <div class="dim-head">
                <span class="dim-name">{{ d.label }}</span>
                <span class="badge" :class="dimBadgeClass(d.status)">
                  {{ dimStatusZh(d.status) }}
                </span>
              </div>
              <p class="dim-exp">{{ d.explanation }}</p>
              <div v-if="resolveDimCites(d).length" class="cite-row">
                <button
                  v-for="cid in resolveDimCites(d)"
                  :key="cid"
                  type="button"
                  class="cite-pill mono"
                  :class="{ active: highlightedId === cid }"
                  @click="focusEvidence(cid)"
                >
                  [{{ cid }}]
                </button>
              </div>
            </div>
          </div>
        </section>

        <!-- Step-by-Step Evidence Chain -->
        <section class="section-block">
          <div class="section-title">可解释推理链路（点击证据编号溯源）</div>
          <ol class="step-list">
            <li v-for="step in arb.reasoning_steps || []" :key="step.step_index" class="step-item">
              <div class="step-num">{{ step.step_index }}</div>
              <div class="step-body">
                <div class="step-head">
                  <strong>{{ step.title }}</strong>
                  <div v-if="step.cited_evidence_ids?.length" class="cite-inline">
                    <button
                      v-for="cid in step.cited_evidence_ids"
                      :key="cid"
                      type="button"
                      class="cite-pill mono"
                      :class="{ active: highlightedId === cid }"
                      @click="focusEvidence(cid)"
                    >
                      [{{ cid }}]
                    </button>
                  </div>
                </div>
                <p>{{ step.detail }}</p>
              </div>
            </li>
          </ol>
        </section>

        <!-- External Evidence Source Cards -->
        <section class="section-block">
          <div class="section-title">
            <span>
              外部溯源证据卡片（VisualNews 知识库 {{ kbEvidences.length }} 条<template v-if="webEvidences.length">
                · 实时联网 Wikipedia {{ webEvidences.length }} 条</template
              >）
            </span>
          </div>
          <div v-if="evidences.length === 0" class="no-ev-box">
            无高于余弦相似度阈值的外部知识库证据，系统已自动启用防幻觉保守策略。
          </div>
          <div v-else class="ev-cards">
            <article
              v-for="ev in evidences"
              :id="`ev-card-${ev.evidence_id}`"
              :key="ev.evidence_id"
              class="ev-card"
              :class="{
                highlighted: highlightedId === ev.evidence_id,
                'ev-card-web': isWebEvidence(ev),
              }"
            >
              <div class="ev-head">
                <div class="ev-id-group">
                  <span class="badge badge-accent mono ev-id-badge">[{{ ev.evidence_id }}]</span>
                  <span v-if="citedByDims.has(ev.evidence_id)" class="badge badge-ok">三维引用</span>
                  <span class="badge" :class="isWebEvidence(ev) ? 'badge-warn' : 'badge-neutral'">
                    {{ isWebEvidence(ev) ? '实时联网 · Wikipedia' : 'VisualNews 知识库' }}
                  </span>
                  <span class="badge" :class="ev.round_found > 1 ? 'badge-warn' : 'badge-neutral'">
                    第{{ ev.round_found }}轮
                  </span>
                </div>
                <span class="ev-sim mono">相似度 {{ ev.similarity_score.toFixed(3) }}</span>
              </div>
              <div class="ev-sim-bar">
                <div
                  class="ev-sim-fill"
                  :style="{ width: `${Math.min(100, Math.max(8, Math.round(ev.similarity_score * 100)))}%` }"
                ></div>
              </div>
              <h4 class="ev-title">{{ ev.title }}</h4>
              <p class="ev-content">{{ ev.content }}</p>
              <div class="ev-meta">
                <span><Calendar :size="12" /> {{ ev.publish_date || '未知日期' }}</span>
                <span><MapPin :size="12" /> {{ ev.location || '未知地点' }}</span>
                <span><Newspaper :size="12" /> {{ ev.source_outlet || '归档语料' }}</span>
                <a
                  v-if="ev.source_url"
                  :href="ev.source_url"
                  target="_blank"
                  rel="noopener noreferrer"
                  style="color:var(--accent);text-decoration:underline;display:inline-flex;align-items:center;gap:3px"
                >
                  <ExternalLink :size="11" /> 原文链接
                </a>
              </div>
            </article>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref } from 'vue'
import {
  AlertTriangle,
  Calendar,
  CheckCircle2,
  Download,
  ExternalLink,
  FileSearch,
  Loader2,
  MapPin,
  Newspaper,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-vue-next'
import { api } from '../api/client'

const props = defineProps({
  result: { type: Object, default: null },
  isRunning: { type: Boolean, default: false },
})

const highlightedId = ref('')
const EVIDENCE_ID_RE = /(VN_TR_\d+|WEB_LIVE_\d+|VN_CUSTOM_[A-Z0-9]+)/g

const arb = computed(() => props.result?.arbitration_output || {})
const evidences = computed(() => props.result?.retrieval_output?.final_evidences || [])
const validEvidenceIdSet = computed(() => new Set(evidences.value.map((e) => e.evidence_id)))

function isWebEvidence(ev) {
  return (
    ev?.source_type === 'live_web' ||
    String(ev?.evidence_id || '').startsWith('WEB_LIVE_') ||
    String(ev?.source_outlet || '').includes('Wikipedia')
  )
}

const kbEvidences = computed(() => evidences.value.filter((ev) => !isWebEvidence(ev)))
const webEvidences = computed(() => evidences.value.filter((ev) => isWebEvidence(ev)))

function resolveDimCites(dim) {
  const out = []
  for (const cid of dim?.cited_evidence_ids || []) {
    const clean = String(cid).replace(/^\[|\]$/g, '').trim()
    if (clean && !out.includes(clean)) out.push(clean)
  }
  const exp = String(dim?.explanation || '')
  for (const m of exp.matchAll(EVIDENCE_ID_RE)) {
    const cid = m[1]
    if (validEvidenceIdSet.value.has(cid) && !out.includes(cid)) {
      out.push(cid)
    }
  }
  // If dimension references external evidence without explicit ID, show top cited KB IDs
  if (out.length === 0 && (arb.value?.cited_evidence_ids || []).length > 0 && dim?.status !== 'UNCERTAIN') {
    for (const cid of (arb.value.cited_evidence_ids || []).slice(0, 2)) {
      if (!out.includes(cid)) out.push(cid)
    }
  }
  return out
}

const citedByDims = computed(() => {
  const s = new Set()
  for (const d of arb.value?.dimensions || []) {
    for (const cid of resolveDimCites(d)) s.add(cid)
  }
  return s
})

const verdictClass = computed(() => {
  const s = props.result?.display_status
  if (s === 'CONSISTENT') return 'verdict-ok'
  if (s === 'INCONSISTENT') return 'verdict-danger'
  return 'verdict-warn'
})

const verdictIcon = computed(() => {
  const s = props.result?.display_status
  if (s === 'CONSISTENT') return CheckCircle2
  if (s === 'INCONSISTENT') return ShieldAlert
  return AlertTriangle
})

function dimBadgeClass(status) {
  if (status === 'MATCH') return 'badge-ok'
  if (status === 'CONFLICT') return 'badge-danger'
  return 'badge-warn'
}

function dimStatusZh(status) {
  if (status === 'MATCH') return '一致 MATCH'
  if (status === 'CONFLICT') return '冲突 CONFLICT'
  return '待核 UNCERTAIN'
}

function focusEvidence(cid) {
  highlightedId.value = cid
  const el = document.getElementById(`ev-card-${cid}`)
  if (el) {
    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }
}
</script>

<style scoped>
@media (min-width: 1241px) {
  .evidence-panel {
    position: sticky;
    top: 76px;
    max-height: calc(100vh - 96px);
  }
}

.empty-state {
  text-align: center;
  padding: 56px 18px;
  color: var(--text-muted);
}

.empty-icon {
  width: 52px;
  height: 52px;
  margin: 0 auto 12px;
  border-radius: 14px;
  background: var(--bg-subtle);
  color: var(--text-secondary);
  display: flex;
  align-items: center;
  justify-content: center;
}

.spinning {
  color: var(--accent);
  animation: spin 1.1s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.empty-state h3 {
  margin: 0 0 6px;
  font-size: 15px;
  color: var(--text-primary);
}

.empty-state p {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.6;
}

.chain-content {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.verdict-card {
  border-radius: 12px;
  padding: 14px;
  border: 1px solid var(--border-subtle);
}

.verdict-ok {
  background: var(--ok-soft);
  border-color: var(--ok-border);
}

.verdict-danger {
  background: var(--danger-soft);
  border-color: var(--danger-border);
}

.verdict-warn {
  background: var(--warn-soft);
  border-color: var(--warn-border);
}

.verdict-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.verdict-status-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
}

.verdict-ok .verdict-status-wrap {
  color: var(--ok);
}
.verdict-danger .verdict-status-wrap {
  color: var(--danger);
}
.verdict-warn .verdict-status-wrap {
  color: var(--warn);
}

.verdict-title {
  font-size: 16px;
  font-weight: 700;
  line-height: 1.2;
}

.verdict-sub {
  font-size: 11px;
  color: var(--text-secondary);
  margin-top: 2px;
}

.conf-box {
  text-align: right;
  background: rgba(255, 255, 255, 0.72);
  border-radius: 8px;
  padding: 5px 10px;
  border: 1px solid rgba(15, 23, 42, 0.06);
  flex-shrink: 0;
  white-space: nowrap;
}

.conf-num {
  font-size: 16px;
  font-weight: 700;
  color: var(--text-primary);
}

.conf-label {
  font-size: 10px;
  color: var(--text-muted);
}

.conf-meter-track {
  margin-top: 10px;
  height: 5px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.08);
  overflow: hidden;
}

.conf-meter-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.55s var(--ease-out);
}

.verdict-ok .conf-meter-fill {
  background: var(--ok);
}

.verdict-danger .conf-meter-fill {
  background: var(--danger);
}

.verdict-warn .conf-meter-fill {
  background: var(--warn);
}

.verdict-summary {
  margin: 10px 0 0;
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--text-primary);
}

.conservative-note {
  margin-top: 10px;
  padding: 8px 10px;
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.78);
  font-size: 12px;
  color: #92400e;
  display: flex;
  gap: 6px;
  align-items: flex-start;
}

.section-block {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.section-title {
  font-size: 12px;
  font-weight: 700;
  color: var(--text-secondary);
  text-transform: uppercase;
  letter-spacing: 0.02em;
}

.dim-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.dim-card {
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 10px 12px;
  background: #fcfcfd;
  transition: border-color 0.18s ease, transform 0.18s var(--ease-out), box-shadow 0.18s ease;
}

.dim-card:hover {
  border-color: var(--border-medium);
  transform: translateY(-1px);
  box-shadow: var(--shadow-xs);
}

.dim-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 5px;
}

.dim-name {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
}

.dim-exp {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.cite-row {
  margin-top: 6px;
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.cite-pill {
  border: 1px solid #bfdbfe;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 11px;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 5px;
  cursor: pointer;
  transition: all 0.15s var(--ease-out);
}

.cite-pill:hover,
.cite-pill.active {
  background: var(--accent);
  color: #ffffff;
  transform: translateY(-1px);
}

.step-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.step-item {
  display: flex;
  gap: 10px;
  align-items: flex-start;
}

.step-num {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  background: var(--text-primary);
  color: #fff;
  font-size: 11px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 1px;
}

.step-body {
  flex: 1;
  min-width: 0;
}

.step-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 12.5px;
  color: var(--text-primary);
}

.cite-inline {
  display: inline-flex;
  gap: 4px;
}

.step-body p {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.no-ev-box {
  padding: 12px;
  border-radius: 8px;
  border: 1px dashed var(--border-medium);
  color: var(--text-muted);
  font-size: 12px;
  text-align: center;
}

.ev-cards {
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.ev-card {
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 11px 12px;
  background: var(--bg-surface);
  transition: border-color 0.2s ease, transform 0.2s var(--ease-out), box-shadow 0.2s ease, background 0.2s ease;
}

.ev-card:hover {
  border-color: var(--border-medium);
  transform: translateY(-1px);
  box-shadow: var(--shadow-sm);
}

.ev-card.highlighted {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14), var(--shadow-sm);
  background: #fafcff;
}

.ev-card-web {
  border-color: var(--warn-border);
  background: #fffdf7;
}

.ev-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 5px;
  flex-wrap: wrap;
}

.ev-id-group {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}

.ev-id-badge {
  flex-shrink: 0;
}

.ev-sim {
  font-size: 11px;
  font-weight: 600;
  color: var(--ok);
}

.ev-sim-bar {
  height: 3px;
  border-radius: 999px;
  background: var(--bg-subtle);
  overflow: hidden;
  margin-bottom: 7px;
}

.ev-sim-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #10b981 0%, #2563eb 100%);
  transition: width 0.5s var(--ease-out);
}

.ev-title {
  margin: 0 0 4px;
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  line-height: 1.4;
}

.ev-content {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.ev-meta {
  margin-top: 8px;
  padding-top: 7px;
  border-top: 1px solid var(--border-subtle);
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 11px;
  color: var(--text-muted);
}

.ev-meta span {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
</style>
