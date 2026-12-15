<template>
  <div class="bm-layout">
    <!-- Top Control Bar -->
    <div class="panel">
      <div class="bm-toolbar">
        <div>
          <h2 class="bm-title">NewsCLIPpings 对比评测与三组消融实验</h2>
          <p class="bm-sub">
            统一二分类主标签评测口径（Accuracy / Precision / Recall / Macro-F1）· 单独汇报 Hit@5 与外部证据不足占比
          </p>
        </div>
        <div class="bm-controls">
          <div class="thr-pill">
            <span>RAG 阈值</span>
            <input type="number" step="0.02" min="0.05" max="0.6" v-model.number="runThreshold" class="input thr-input mono" />
          </div>
          <button type="button" class="btn btn-primary" :disabled="running" @click="triggerRun">
            <Play v-if="!running" :size="14" />
            <Loader2 v-else :size="14" class="spin" />
            <span>{{ running ? '正在执行 5 组对比评测...' : '重新运行对比与消融实验' }}</span>
          </button>
        </div>
      </div>
    </div>

    <template v-if="activeRun">
      <!-- Key KPI Strip -->
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">多智能体方案 Accuracy</div>
          <div class="kpi-val mono">{{ fullScheme?.accuracy?.toFixed(2) }}%</div>
          <div class="kpi-delta ok">
            较单模型基线 +{{ ((fullScheme?.accuracy || 0) - (singleScheme?.accuracy || 0)).toFixed(2) }}%
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">多智能体 Macro-F1</div>
          <div class="kpi-val mono">{{ fullScheme?.macro_f1?.toFixed(2) }}%</div>
          <div class="kpi-delta ok">
            较单模型基线 +{{ ((fullScheme?.macro_f1 || 0) - (singleScheme?.macro_f1 || 0)).toFixed(2) }}%
          </div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">外部证据有效命中率 (Hit@5)</div>
          <div class="kpi-val mono">{{ fullScheme?.hit_at_5?.toFixed(1) }}%</div>
          <div class="kpi-delta">单轮补检触发率 {{ fullScheme?.feedback_trigger_rate?.toFixed(1) }}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">防同源泄漏核查</div>
          <div class="kpi-val">{{ activeRun.anti_leakage_verified ? 'PASS' : 'WARN' }}</div>
          <div class="kpi-delta">评测样本 {{ activeRun.sample_count }} 条（1:1 均衡）</div>
        </div>
      </div>

      <!-- Visual Comparison Bars + Full Thesis Table -->
      <div class="bm-grid">
        <div class="panel">
          <div class="panel-header">
            <h3 class="panel-title">
              <BarChart3 :size="15" />
              <span>Accuracy 与 Macro-F1 可视化对比</span>
            </h3>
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
                <span class="metric-num mono">{{ sc.accuracy.toFixed(1) }}%</span>
              </div>
              <div class="metric-bar-row">
                <span class="metric-tag">F1</span>
                <div class="bar-track">
                  <div class="bar-fill f1" :class="{ highlight: sc.key === 'multi_agent_full' }" :style="{ width: `${sc.macro_f1}%` }"></div>
                </div>
                <span class="metric-num mono">{{ sc.macro_f1.toFixed(1) }}%</span>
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
                  <th>Hit@5</th>
                  <th>证据不足占比</th>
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
                  <td class="mono">{{ sc.insufficient_ratio.toFixed(1) }}%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Typical Case Study Comparisons -->
      <div class="panel">
        <div class="panel-header">
          <h3 class="panel-title">
            <GitCompare :size="15" />
            <span>典型案例证据链定性对比（验证可解释性与单轮补检价值）</span>
          </h3>
        </div>
        <div class="panel-body case-grid">
          <div v-for="cs in activeRun.case_studies || []" :key="cs.sample_id" class="case-card">
            <div class="case-head">
              <span class="badge badge-accent mono">{{ cs.sample_id }}</span>
              <span class="badge badge-danger">{{ cs.ground_truth }}</span>
            </div>
            <p class="case-caption">{{ cs.caption }}</p>

            <div class="compare-rows">
              <div class="cmp-box">
                <div class="cmp-top">
                  <strong>同基座单模型直判</strong>
                  <span class="badge" :class="cs.single_model.correct ? 'badge-ok' : 'badge-danger'">
                    {{ cs.single_model.prediction }}（{{ cs.single_model.correct ? '正确' : '漏判' }}）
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
                    <span class="badge badge-ok">{{ cs.multi_agent_full.prediction }} ✓</span>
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
import { BarChart3, GitCompare, Loader2, Play, Table2 } from 'lucide-vue-next'
import { api } from '../api/client'

const runs = ref([])
const activeRun = ref(null)
const running = ref(false)
const runThreshold = ref(0.22)

const schemes = computed(() => activeRun.value?.metrics?.schemes || [])
const fullScheme = computed(() => schemes.value.find((s) => s.key === 'multi_agent_full'))
const singleScheme = computed(() => schemes.value.find((s) => s.key === 'single_model_baseline'))

async function loadRuns() {
  runs.value = await api.getBenchmarkRuns()
  if (runs.value.length > 0) {
    activeRun.value = runs.value[0]
    runThreshold.value = activeRun.value.similarity_threshold || 0.22
  }
}

async function triggerRun() {
  running.value = true
  try {
    const newRun = await api.runBenchmark({
      run_name: `NewsCLIPpings 对比消融评测 (阈值=${runThreshold.value.toFixed(2)})`,
      similarity_threshold: runThreshold.value,
    })
    runs.value.unshift(newRun)
    activeRun.value = newRun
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
  padding: 16px 18px;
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
  gap: 10px;
}

.thr-pill {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12.5px;
  color: var(--text-secondary);
}

.thr-input {
  width: 78px;
  padding: 6px 8px;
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
  grid-template-columns: 440px 1fr;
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
  gap: 14px;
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
