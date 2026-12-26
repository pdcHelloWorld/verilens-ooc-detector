<template>
  <div class="bm-layout">
    <!-- Top Control Bar -->
    <div class="panel">
      <div class="bm-toolbar">
        <div>
          <h2 class="bm-title">NewsCLIPpings 对比评测与三组消融实验（V5.1 · 归档实测 150 条）</h2>
          <p class="bm-sub">
            基于官方 NewsCLIPpings 真图（隔离测试池 200 条，归档实测 150 条 1:1 均衡集）与 VisualNews 3,500 条防同源泄漏知识库（deepseek-flash），支持论文三线表一键导出
          </p>
        </div>
        <div class="bm-controls">
          <select v-if="runs.length > 1" v-model="selectedRunId" class="select run-select">
            <option v-for="r in runs" :key="r.id" :value="r.id">
              {{ r.run_name }} ({{ r.sample_count }}条)
            </option>
          </select>
          <a
            v-if="activeRun"
            :href="api.getBenchmarkExportUrl(activeRun.id)"
            download
            class="btn"
          >
            <Download :size="14" />
            导出论文三线表 (.md)
          </a>
        </div>
      </div>

      <!-- Live Benchmark Trigger Strip -->
      <div class="trigger-strip">
        <div class="trigger-left">
          <label class="inline-opt">
            <span>实测样本量</span>
            <select v-model.number="runSamples" class="select mini-select mono">
              <option :value="20">20 条 (10+10 快速)</option>
              <option :value="60">60 条 (30+30 演示集)</option>
              <option :value="120">120 条 (60+60)</option>
              <option :value="150">150 条 (75+75 归档实测)</option>
              <option :value="200">200 条 (100+100 全量测试池)</option>
            </select>
          </label>
          <label class="inline-opt">
            <span>RAG 阈值</span>
            <input
              type="number"
              step="0.02"
              min="0.05"
              max="0.6"
              :value="runThreshold.toFixed(2)"
              class="input thr-input mono"
              @change="onThresholdChange"
            />
          </label>
        </div>
        <div class="trigger-right">
          <button
            v-if="!apiReady"
            type="button"
            class="btn btn-sm"
            @click="$emit('open-settings')"
          >
            去配置 API Key
          </button>
          <button
            type="button"
            class="btn btn-primary btn-sm"
            :disabled="!apiReady || running"
            @click="triggerRun"
          >
            <Play v-if="!running" :size="13" />
            <Loader2 v-else :size="13" class="spin" />
            <span>{{ running ? '正在执行 5 组对比评测（带缓存续跑）...' : '运行新的对比与消融实验' }}</span>
          </button>
        </div>
      </div>
      <div v-if="!apiReady" class="bm-warn">
        请先在「模型配置」中填入 API Key，方可发起新的实时评测；下方默认展示已归档的 150 条实测结果。
      </div>
      <div v-if="runError" class="bm-error">{{ runError }}</div>
    </div>

    <template v-if="activeRun">
      <!-- Honest Evaluation Discussion Summary -->
      <div class="honest-callout">
        <strong>150 条实测结论讨论：</strong>
        <span>
          本文多智能体完整版在<strong>失实召回率（{{ fullScheme?.recall?.toFixed(2) }}% vs {{ singleScheme?.recall?.toFixed(2) }}%）</strong>、
          <strong>外部证据命中率（Hit@5={{ fullScheme?.hit_at_5?.toFixed(1) }}%）</strong>与结构化证据链可解释性上优于单模型直判；
          但因双通道复核对疑似图文错位更敏感，误报数相对更高（FP={{ fullScheme?.fp }} vs {{ singleScheme?.fp }}），
          导致整体准确率（{{ fullScheme?.accuracy?.toFixed(2) }}% vs {{ singleScheme?.accuracy?.toFixed(2) }}%）与 Macro-F1（{{ fullScheme?.macro_f1?.toFixed(2) }}% vs {{ singleScheme?.macro_f1?.toFixed(2) }}%）略低于同基座单模型直判。
        </span>
      </div>

      <!-- Key KPI Strip -->
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">多智能体方案 Accuracy</div>
          <div class="kpi-val mono">{{ fullScheme?.accuracy?.toFixed(2) }}%</div>
          <div class="kpi-delta" :class="accDelta >= 0 ? 'ok' : ''">
            较单模型基线 {{ accDelta >= 0 ? '+' : '' }}{{ accDelta.toFixed(2) }}%（FP={{ fullScheme?.fp }} vs {{ singleScheme?.fp }}）
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">失实召回率 Recall（OOC）</div>
          <div class="kpi-val mono">{{ fullScheme?.recall?.toFixed(2) }}%</div>
          <div class="kpi-delta" :class="recDelta >= 0 ? 'ok' : ''">
            较单模型基线 {{ recDelta >= 0 ? '+' : '' }}{{ recDelta.toFixed(2) }}%（TP={{ fullScheme?.tp }} vs {{ singleScheme?.tp }}）
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">外部证据有效命中率 (Hit@5)</div>
          <div class="kpi-val mono">{{ fullScheme?.hit_at_5?.toFixed(1) }}%</div>
          <div class="kpi-delta">单轮补检触发率 {{ fullScheme?.feedback_trigger_rate?.toFixed(1) }}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">防同源泄漏核查 · 数据规模</div>
          <div class="kpi-val">{{ activeRun.anti_leakage_verified ? 'PASS' : 'WARN' }}</div>
          <div class="kpi-delta">
            归档实测 {{ activeRun.sample_count }} 条 · KB {{ activeRun.metrics?.anti_leakage_audit?.kb_total_articles || '-' }} 条
          </div>
        </div>
      </div>

      <!-- Visual Comparison Bars + Full Thesis Table -->
      <div class="bm-grid">
        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">
              <BarChart3 :size="15" />
              <span>Accuracy 与 Macro-F1 柱状对比</span>
            </h3>
            <span class="badge badge-accent mono">{{ activeRun.metrics?.model_name || 'deepseek-flash' }}</span>
          </div>
          <div class="panel-body bar-list">
            <div v-for="sc in schemes" :key="sc.key" class="bar-group">
              <div class="bar-label-row">
                <span class="bar-name">{{ sc.name }}</span>
                <span class="badge badge-neutral mono">{{ sc.tag }}</span>
              </div>
              <div class="metric-bar-row">
                <span class="metric-tag">Acc</span>
                <div class="bar-track">
                  <div class="bar-fill acc" :class="{ highlight: sc.key === 'multi_agent_full' }" :style="{ width: `${sc.accuracy}%` }"></div>
                </div>
                <span class="metric-num mono">{{ sc.accuracy.toFixed(2) }}%</span>
              </div>
              <div class="metric-bar-row">
                <span class="metric-tag">F1</span>
                <div class="bar-track">
                  <div class="bar-fill f1" :class="{ highlight: sc.key === 'multi_agent_full' }" :style="{ width: `${sc.macro_f1}%` }"></div>
                </div>
                <span class="metric-num mono">{{ sc.macro_f1.toFixed(2) }}%</span>
              </div>
            </div>

            <!-- Confusion Matrix Comparison (Multi-Agent vs Single-Model) -->
            <div v-if="fullScheme && singleScheme" class="cm-section">
              <div class="cm-title">混淆矩阵对比（TP / FP / FN / TN）</div>
              <div class="cm-pair">
                <div class="cm-box">
                  <div class="cm-head">本文多智能体</div>
                  <div class="cm-grid mono">
                    <span class="cm-ok">TP={{ fullScheme.tp }}</span>
                    <span class="cm-err">FP={{ fullScheme.fp }}</span>
                    <span class="cm-err">FN={{ fullScheme.fn }}</span>
                    <span class="cm-ok">TN={{ fullScheme.tn }}</span>
                  </div>
                </div>
                <div class="cm-box">
                  <div class="cm-head">单模型直判基线</div>
                  <div class="cm-grid mono">
                    <span class="cm-ok">TP={{ singleScheme.tp }}</span>
                    <span class="cm-err">FP={{ singleScheme.fp }}</span>
                    <span class="cm-err">FN={{ singleScheme.fn }}</span>
                    <span class="cm-ok">TN={{ singleScheme.tn }}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">
              <Table2 :size="15" />
              <span>实验指标汇总表（可直接用于论文第 5 章）</span>
            </h3>
          </div>
          <div class="panel-body table-wrap">
            <table class="thesis-table">
              <thead>
                <tr>
                  <th>评测方案</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>Macro-F1</th>
                  <th>Hit@5<sup>*</sup></th>
                  <th>补检触发</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="sc in schemes" :key="sc.key" :class="{ 'row-highlight': sc.key === 'multi_agent_full' }">
                  <td>
                    <div class="td-name">{{ sc.name }}</div>
                    <div class="td-sub">{{ sc.tag }}</div>
                  </td>
                  <td class="mono"><strong>{{ sc.accuracy.toFixed(2) }}%</strong></td>
                  <td class="mono">{{ sc.precision.toFixed(2) }}%</td>
                  <td class="mono">{{ sc.recall.toFixed(2) }}%</td>
                  <td class="mono"><strong>{{ sc.macro_f1.toFixed(2) }}%</strong></td>
                  <td class="mono">{{ sc.hit_at_5.toFixed(1) }}%</td>
                  <td class="mono">{{ (sc.feedback_trigger_rate || 0).toFixed(1) }}%</td>
                </tr>
              </tbody>
            </table>
            <p class="table-footnote">
              <sup>*</sup> 注：消融组 1（w/o RAG）与核心基线（Single-Model Direct）按架构定义未接入外部 RAG 知识库，故 Hit@5 恒为 0.0%（设计口径使然，并非检索失效）。
            </p>
          </div>
        </div>
      </div>

      <!-- Typical Case Study Comparisons -->
      <div class="panel">
        <div class="panel-header">
          <h3 class="panel-title">
            <GitCompare :size="15" />
            <span>典型案例证据链定性对比（召回率、证据溯源与可解释性剖析）</span>
          </h3>
        </div>
        <div class="panel-body case-grid">
          <div v-for="cs in activeRun.case_studies || []" :key="cs.sample_id" class="case-card">
            <div class="case-head">
              <span class="badge badge-accent mono">{{ cs.sample_id }}</span>
              <span class="badge" :class="cs.ground_truth.includes('OOC') ? 'badge-danger' : 'badge-ok'">
                {{ cs.ground_truth }}
              </span>
            </div>
            <img v-if="cs.image_url" :src="cs.image_url" :alt="cs.sample_id" class="case-img" />
            <p class="case-caption">{{ cs.caption }}</p>

            <div class="compare-rows">
              <div class="cmp-box">
                <div class="cmp-top">
                  <strong>同基座单模型直判</strong>
                  <span class="badge" :class="cs.single_model.correct ? 'badge-ok' : 'badge-danger'">
                    {{ cs.single_model.prediction }}（{{ cs.single_model.correct ? '正确' : '误判' }}）
                  </span>
                </div>
                <p>{{ cs.single_model.explanation }}</p>
              </div>

              <div class="cmp-box">
                <div class="cmp-top">
                  <strong>消融组：去单轮补检反馈</strong>
                  <span class="badge" :class="cs.ablation_no_feedback.correct ? 'badge-ok' : 'badge-warn'">
                    {{ cs.ablation_no_feedback.prediction }}（{{ cs.ablation_no_feedback.correct ? '正确' : '未命中' }}）
                  </span>
                </div>
                <p>{{ cs.ablation_no_feedback.explanation }}</p>
              </div>

              <div class="cmp-box cmp-win">
                <div class="cmp-top">
                  <strong>本文多智能体（完整版）</strong>
                  <div class="cmp-badges">
                    <span v-if="cs.multi_agent_full.re_retrieval_triggered" class="badge badge-warn">触发补检</span>
                    <span class="badge" :class="cs.multi_agent_full.correct ? 'badge-ok' : 'badge-danger'">
                      {{ cs.multi_agent_full.prediction }} {{ cs.multi_agent_full.correct ? '✓' : '✗' }}
                    </span>
                  </div>
                </div>
                <p>{{ cs.multi_agent_full.explanation }}</p>
                <div v-if="cs.multi_agent_full.cited_evidences?.length" class="cmp-cites">
                  引用证据：
                  <span v-for="eid in cs.multi_agent_full.cited_evidences" :key="eid" class="badge badge-accent mono">
                    [{{ eid }}]
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { BarChart3, Download, GitCompare, Loader2, Play, Table2 } from 'lucide-vue-next'
import { api } from '../api/client'

defineProps({
  apiReady: { type: Boolean, default: false },
})

defineEmits(['open-settings'])

const runs = ref([])
const selectedRunId = ref('')
const running = ref(false)
const runError = ref('')
const runSamples = ref(150)
const runThreshold = ref(0.24)

const activeRun = computed(() => runs.value.find((r) => r.id === selectedRunId.value) || runs.value[0] || null)
const schemes = computed(() => activeRun.value?.metrics?.schemes || [])
const fullScheme = computed(() => schemes.value.find((s) => s.key === 'multi_agent_full'))
const singleScheme = computed(() => schemes.value.find((s) => s.key === 'single_model_baseline'))
const accDelta = computed(() => (fullScheme.value?.accuracy || 0) - (singleScheme.value?.accuracy || 0))
const recDelta = computed(() => (fullScheme.value?.recall || 0) - (singleScheme.value?.recall || 0))

function normalizeThreshold(val) {
  const n = Number(val)
  if (Number.isNaN(n)) return 0.24
  return Math.round(Math.min(0.6, Math.max(0.05, n)) * 100) / 100
}

function onThresholdChange(e) {
  runThreshold.value = normalizeThreshold(e.target.value)
}

async function loadRuns() {
  runs.value = await api.getBenchmarkRuns()
  if (runs.value.length > 0) {
    const picked = runs.value[0]
    selectedRunId.value = picked.id
    runThreshold.value = normalizeThreshold(picked.similarity_threshold ?? 0.24)
    if ([20, 60, 120, 150, 200].includes(picked.sample_count)) {
      runSamples.value = picked.sample_count
    }
  }
}

async function triggerRun() {
  running.value = true
  runError.value = ''
  try {
    const thr = normalizeThreshold(runThreshold.value)
    const newRun = await api.runBenchmark({
      run_name: `NewsCLIPpings 真实 MLLM 实测 (${runSamples.value}条 · 阈值=${thr.toFixed(2)})`,
      similarity_threshold: thr,
      mode: 'live_mllm',
      max_samples: runSamples.value,
    })
    runs.value.unshift(newRun)
    selectedRunId.value = newRun.id
  } catch (e) {
    runError.value = e.message || '评测执行失败'
  } finally {
    running.value = false
  }
}

onMounted(loadRuns)
</script>

<style scoped>
.bm-layout {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.bm-toolbar {
  padding: 15px 18px 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.bm-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
}

.bm-sub {
  margin: 3px 0 0;
  font-size: 12.5px;
  color: var(--text-muted);
}

.bm-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.run-select {
  max-width: 300px;
  padding: 6px 10px;
}

.trigger-strip {
  padding: 10px 18px;
  border-top: 1px solid var(--border-subtle);
  background: #fafafa;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.trigger-left {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}

.inline-opt {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-secondary);
}

.mini-select {
  width: auto;
  padding: 5px 8px;
  font-size: 12px;
}

.thr-input {
  width: 72px;
  padding: 5px 8px;
  font-size: 12px;
}

.trigger-right {
  display: flex;
  align-items: center;
  gap: 8px;
}

.bm-warn {
  margin: 0 18px 12px;
  padding: 8px 11px;
  border-radius: 8px;
  background: var(--warn-soft);
  border: 1px solid var(--warn-border);
  color: #92400e;
  font-size: 12px;
}

.bm-error {
  margin: 0 18px 12px;
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--danger-soft);
  border: 1px solid var(--danger-border);
  color: var(--danger);
  font-size: 12px;
}

.honest-callout {
  padding: 12px 15px;
  border-radius: 11px;
  background: #f8fafc;
  border: 1px solid var(--border-medium);
  font-size: 12.5px;
  line-height: 1.65;
  color: var(--text-secondary);
}

.honest-callout strong {
  color: var(--text-primary);
}

.table-footnote {
  margin: 10px 0 0;
  font-size: 11.5px;
  color: var(--text-muted);
  line-height: 1.5;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 14px;
}

@media (max-width: 960px) {
  .kpi-grid {
    grid-template-columns: repeat(2, 1fr);
  }
}

.kpi-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: var(--shadow-xs);
}

.kpi-label {
  font-size: 12px;
  color: var(--text-muted);
  font-weight: 500;
}

.kpi-val {
  font-size: 24px;
  font-weight: 700;
  margin: 4px 0;
  color: var(--text-primary);
}

.kpi-delta {
  font-size: 12px;
  color: var(--text-secondary);
}

.kpi-delta.ok {
  color: var(--ok);
  font-weight: 600;
}

.bm-grid {
  display: grid;
  grid-template-columns: 450px 1fr;
  gap: 16px;
}

@media (max-width: 1120px) {
  .bm-grid {
    grid-template-columns: 1fr;
  }
}

.bar-list {
  display: flex;
  flex-direction: column;
  gap: 13px;
}

.bar-group {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.bar-label-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.bar-name {
  font-size: 12.5px;
  font-weight: 600;
}

.metric-bar-row {
  display: grid;
  grid-template-columns: 30px 1fr 48px;
  align-items: center;
  gap: 8px;
}

.metric-tag {
  font-size: 11px;
  color: var(--text-muted);
  font-weight: 600;
}

.bar-track {
  height: 8px;
  border-radius: 999px;
  background: var(--bg-subtle);
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.35s ease;
}

.bar-fill.acc {
  background: #64748b;
}

.bar-fill.acc.highlight {
  background: var(--accent);
}

.bar-fill.f1 {
  background: #94a3b8;
}

.bar-fill.f1.highlight {
  background: var(--ok);
}

.metric-num {
  font-size: 11.5px;
  text-align: right;
  color: var(--text-secondary);
}

.cm-section {
  border-top: 1px solid var(--border-subtle);
  padding-top: 11px;
}

.cm-title {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 8px;
}

.cm-pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.cm-box {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 8px 10px;
  background: #fafafa;
}

.cm-head {
  font-size: 11.5px;
  font-weight: 600;
  margin-bottom: 6px;
}

.cm-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 4px;
  font-size: 11.5px;
}

.cm-ok {
  background: var(--ok-soft);
  color: var(--ok);
  padding: 3px 6px;
  border-radius: 5px;
  text-align: center;
  font-weight: 600;
}

.cm-err {
  background: var(--danger-soft);
  color: var(--danger);
  padding: 3px 6px;
  border-radius: 5px;
  text-align: center;
  font-weight: 600;
}

.table-wrap {
  overflow-x: auto;
}

.thesis-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}

.thesis-table th,
.thesis-table td {
  padding: 10px 10px;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
}

.thesis-table th {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-muted);
  background: #fafafa;
}

.thesis-table tr.row-highlight {
  background: var(--accent-soft);
}

.td-name {
  font-weight: 600;
  color: var(--text-primary);
}

.td-sub {
  font-size: 11px;
  color: var(--text-muted);
}

.case-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 14px;
}

.case-card {
  border: 1px solid var(--border-subtle);
  border-radius: 11px;
  padding: 13px;
  background: #fcfcfd;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.case-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.case-img {
  width: 100%;
  height: 150px;
  object-fit: cover;
  border-radius: 8px;
  border: 1px solid var(--border-subtle);
}

.case-caption {
  margin: 0;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 8px 10px;
}

.compare-rows {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.cmp-box {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 9px 10px;
  background: var(--bg-surface);
  font-size: 12px;
}

.cmp-win {
  border-color: var(--ok-border);
  background: var(--ok-soft);
}

.cmp-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 4px;
  flex-wrap: wrap;
}

.cmp-badges {
  display: flex;
  gap: 4px;
}

.cmp-box p {
  margin: 0;
  color: var(--text-secondary);
  line-height: 1.5;
}

.cmp-cites {
  margin-top: 6px;
  font-size: 11.5px;
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}

.spin {
  animation: spin 1s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}
</style>
