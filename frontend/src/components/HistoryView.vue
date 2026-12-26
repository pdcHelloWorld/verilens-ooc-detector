<template>
  <div class="panel">
    <div class="panel-header hist-header">
      <h2 class="panel-title">
        <History :size="16" />
        <span>检测记录归档（{{ records.length }}）</span>
      </h2>
      <div class="hist-filters">
        <select v-model="statusFilter" class="select hist-select" @change="loadRecords">
          <option value="ALL">全部判定状态</option>
          <option value="INCONSISTENT">脱离语境失实</option>
          <option value="CONSISTENT">图文一致</option>
          <option value="INSUFFICIENT_EVIDENCE">证据不足待核</option>
        </select>
        <input
          v-model="keyword"
          class="input hist-search"
          placeholder="检索配文或结论摘要..."
          @input="loadRecords"
        />
      </div>
    </div>

    <div class="panel-body">
      <div v-if="records.length === 0" class="hist-empty">
        暂无检测记录，请先在“检测工作台”提交图文核查任务。
      </div>

      <div v-else class="hist-list">
        <div v-for="rec in records" :key="rec.record_id" class="hist-card">
          <img :src="rec.image_url" alt="缩略图" class="hist-thumb" />
          <div class="hist-main">
            <div class="hist-top">
              <span class="badge" :class="statusClass(rec.display_status)">
                {{ statusZh(rec.display_status) }}
              </span>
              <span class="badge badge-neutral mono">置信度 {{ Math.round(rec.confidence * 100) }}%</span>
              <span v-if="rec.re_retrieval_triggered" class="badge badge-warn">触发单轮补检</span>
              <span class="badge badge-neutral mono">{{ rec.llm_provider }}</span>
              <span class="hist-time mono">{{ formatTime(rec.created_at) }} · {{ rec.latency_ms }}ms</span>
            </div>
            <div class="hist-caption">{{ rec.caption }}</div>
            <div class="hist-summary">{{ rec.evidence_summary }}</div>
          </div>
          <div class="hist-actions">
            <a
              :href="api.getHistoryPdfExportUrl(rec.record_id)"
              download
              class="btn btn-sm"
              title="下载 PDF 核查报告"
            >
              <Download :size="12" />
              PDF
            </a>
            <button type="button" class="btn btn-sm btn-primary" @click="replay(rec.record_id)">
              <ExternalLink :size="12" />
              回放证据链
            </button>
            <button
              type="button"
              class="btn btn-sm btn-danger-ghost"
              title="删除该检测记录"
              @click="remove(rec.record_id)"
            >
              <Trash2 :size="13" />
            </button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import { Download, ExternalLink, History, Trash2 } from 'lucide-vue-next'
import { api } from '../api/client'

const emit = defineEmits(['replay-record'])

const records = ref([])
const statusFilter = ref('ALL')
const keyword = ref('')

async function loadRecords() {
  records.value = await api.getHistory({
    status: statusFilter.value,
    keyword: keyword.value,
  })
}

async function replay(recordId) {
  const full = await api.getHistoryDetail(recordId)
  emit('replay-record', full)
}

async function remove(recordId) {
  if (!window.confirm('确认删除这条检测记录吗？删除后无法恢复。')) {
    return
  }
  await api.deleteHistory(recordId)
  await loadRecords()
}

function statusClass(s) {
  if (s === 'CONSISTENT') return 'badge-ok'
  if (s === 'INCONSISTENT') return 'badge-danger'
  return 'badge-warn'
}

function statusZh(s) {
  if (s === 'CONSISTENT') return '图文一致'
  if (s === 'INCONSISTENT') return '脱离语境失实'
  return '证据不足待核'
}

function formatTime(iso) {
  if (!iso) return ''
  const normalized = /Z$|[+-]\d{2}:\d{2}$/.test(iso) ? iso : `${iso}Z`
  const dt = new Date(normalized)
  if (Number.isNaN(dt.getTime())) {
    return `${iso.replace('T', ' ').slice(0, 19)}（北京时间）`
  }
  const parts = new Intl.DateTimeFormat('zh-CN', {
    timeZone: 'Asia/Shanghai',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).formatToParts(dt)
  const get = (t) => parts.find((p) => p.type === t)?.value || ''
  return `${get('year')}-${get('month')}-${get('day')} ${get('hour')}:${get('minute')}:${get('second')}（北京时间）`
}

onMounted(loadRecords)
defineExpose({ loadRecords })
</script>

<style scoped>
.hist-header {
  flex-wrap: wrap;
}

.hist-filters {
  display: flex;
  gap: 8px;
  align-items: center;
}

.hist-select {
  width: 150px;
  padding: 6px 8px;
}

.hist-search {
  width: 220px;
  padding: 6px 10px;
}

.hist-empty {
  text-align: center;
  padding: 48px 16px;
  color: var(--text-muted);
}

.hist-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.hist-card {
  display: flex;
  gap: 14px;
  align-items: center;
  border: 1px solid var(--border-subtle);
  border-radius: 11px;
  padding: 12px;
  background: #fcfcfd;
}

@media (max-width: 720px) {
  .hist-card {
    flex-direction: column;
    align-items: stretch;
  }
}

.hist-thumb {
  width: 104px;
  height: 70px;
  object-fit: cover;
  border-radius: 8px;
  flex-shrink: 0;
}

.hist-main {
  flex: 1;
  min-width: 0;
}

.hist-top {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 5px;
}

.hist-time {
  margin-left: auto;
  font-size: 11px;
  color: var(--text-muted);
}

.hist-caption {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 3px;
}

.hist-summary {
  font-size: 12px;
  color: var(--text-secondary);
}

.hist-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}
</style>
