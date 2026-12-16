<template>
  <div class="workspace-root">
    <!-- Optional Side-by-Side Single-Model vs Multi-Agent Comparison Strip (V2.0 Defense Showcase) -->
    <div v-if="compareResult" class="compare-banner panel">
      <div class="panel-header">
        <h3 class="panel-title">
          <GitCompare :size="16" />
          <span>同屏对照：同基座单模型直判 vs 本文四类多智能体协同</span>
        </h3>
        <button type="button" class="btn btn-sm" @click="compareResult = null">关闭对比栏</button>
      </div>
      <div class="compare-grid">
        <!-- Single Model Card -->
        <div class="cmp-col cmp-single">
          <div class="cmp-col-head">
            <span class="cmp-col-title">基线：同基座单模型直判（Single-Model Direct）</span>
            <span class="badge" :class="statusBadge(compareResult.single_model.display_status)">
              {{ compareResult.single_model.display_label_zh }}
            </span>
          </div>
          <div class="cmp-meta mono">
            置信度 {{ Math.round((compareResult.single_model.confidence || 0) * 100) }}% ·
            耗时 {{ compareResult.single_model.latency_ms }}ms ·
            外部证据：无（黑盒直判）
          </div>
          <p class="cmp-text">{{ compareResult.single_model.explanation }}</p>
        </div>

        <!-- Multi-Agent Card -->
        <div class="cmp-col cmp-multi">
          <div class="cmp-col-head">
            <span class="cmp-col-title">本文方案：四类多智能体 + 防泄漏 RAG 证据链</span>
            <div class="cmp-badge-group">
              <span v-if="compareResult.multi_agent.re_retrieval_triggered" class="badge badge-warn">触发单轮补检</span>
              <span class="badge" :class="statusBadge(compareResult.multi_agent.display_status)">
                {{ compareResult.multi_agent.arbitration_output.display_label_zh }}
              </span>
            </div>
          </div>
          <div class="cmp-meta mono">
            置信度 {{ Math.round((compareResult.multi_agent.confidence || 0) * 100) }}% ·
            耗时 {{ compareResult.multi_agent.latency_ms }}ms ·
            检索 {{ compareResult.multi_agent.retrieval_rounds }} 轮 ·
            引用证据：{{
              compareResult.multi_agent.arbitration_output.cited_evidence_ids?.length
                ? compareResult.multi_agent.arbitration_output.cited_evidence_ids.map((x) => `[${x}]`).join(' ')
                : '保守模式（无外部直接命中）'
            }}
          </div>
          <p class="cmp-text">{{ compareResult.multi_agent.arbitration_output.verdict_summary }}</p>
        </div>
      </div>
    </div>

    <div class="studio-grid">
      <!-- Left Panel: Submission & Curated Demo Samples -->
      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">
            <UploadCloud :size="16" />
            <span>图文送检台</span>
          </h2>
          <button type="button" class="btn btn-sm" @click="resetForm" :disabled="isRunning">
            <RotateCcw :size="12" />
            重置
          </button>
        </div>

        <div class="panel-body submit-body">
          <!-- Drag-and-drop Image Dropzone -->
          <div>
            <label class="field-label">待核验图片（支持拖拽 / 点击上传）</label>
            <div
              class="dropzone"
              :class="{ dragging: isDragging, 'has-img': !!previewUrl }"
              @dragover.prevent="isDragging = true"
              @dragleave.prevent="isDragging = false"
              @drop.prevent="handleDrop"
              @click="fileInput?.click()"
            >
              <input
                ref="fileInput"
                type="file"
                accept="image/*"
                hidden
                @change="handleFileSelect"
              />
              <img v-if="previewUrl" :src="previewUrl" alt="待检图片预览" class="preview-img" />
              <div v-else class="dropzone-placeholder">
                <ImagePlus :size="24" />
                <span>拖拽图片到此处，或点击上传</span>
                <small>支持 JPG / PNG / WebP · 或直接选用下方演示样例</small>
              </div>
              <div v-if="previewUrl" class="img-overlay-hint">点击更换图片</div>
            </div>
          </div>

          <!-- Caption Textarea -->
          <div>
            <label class="field-label" for="caption-input">待检新闻配文 / 社交文案</label>
            <textarea
              id="caption-input"
              v-model="caption"
              class="textarea"
              rows="4"
              placeholder="请输入需要核查的图文配文内容，支持中文新闻或英文 NewsCLIPpings 配文..."
            ></textarea>
          </div>

          <!-- Quick Options -->
          <div class="option-row">
            <label class="switch-label">
              <input type="checkbox" v-model="enableFeedback" />
              <span>启用单轮补检反馈（Query 改写）</span>
            </label>
          </div>

          <div v-if="errorMsg" class="error-box">{{ errorMsg }}</div>

          <div class="action-btns">
            <button
              id="btn-start-detect"
              type="button"
              class="btn btn-primary submit-btn"
              :disabled="isRunning || !canSubmit"
              @click="startDetection"
            >
              <Play v-if="!isRunning || compareLoading" :size="15" />
              <Loader2 v-else :size="15" class="spin" />
              <span>{{ isRunning && !compareLoading ? '多智能体核查中...' : '启动多智能体检测' }}</span>
            </button>

            <button
              id="btn-start-compare"
              type="button"
              class="btn submit-btn"
              :disabled="isRunning || !canSubmit"
              @click="startSideBySideCompare"
            >
              <GitCompare v-if="!compareLoading" :size="14" />
              <Loader2 v-else :size="14" class="spin" />
              <span>{{ compareLoading ? '正在同屏对比单模型与多智能体...' : '同屏对比：单模型直判 vs 多智能体' }}</span>
            </button>
          </div>

          <!-- Curated Built-in Samples (Chinese + Real NewsCLIPpings Tabs) -->
          <div class="samples-section">
            <div class="sample-tabs">
              <button
                type="button"
                class="sample-tab"
                :class="{ active: sampleTab === 'all' }"
                @click="sampleTab = 'all'"
              >
                全部 ({{ samples.length }})
              </button>
              <button
                type="button"
                class="sample-tab"
                :class="{ active: sampleTab === 'cn' }"
                @click="sampleTab = 'cn'"
              >
                中文场景 (6)
              </button>
              <button
                type="button"
                class="sample-tab"
                :class="{ active: sampleTab === 'nc' }"
                @click="sampleTab = 'nc'"
              >
                NewsCLIP 真图
              </button>
            </div>
            <div class="sample-list">
              <button
                v-for="s in filteredSamples"
                :key="s.id"
                type="button"
                class="sample-card"
                :class="{ active: activeSampleId === s.id }"
                @click="selectSample(s)"
              >
                <img :src="s.image_url" :alt="s.title" class="sample-thumb" />
                <div class="sample-info">
                  <div class="sample-top">
                    <span class="sample-name" :title="s.title">{{ s.title }}</span>
                  </div>
                  <div class="sample-tags">
                    <span class="badge" :class="sampleTagClass(s.tag_type)">{{ s.tag }}</span>
                  </div>
                </div>
              </button>
            </div>
          </div>
        </div>
      </div>

      <!-- Center Panel: Coze/Dify Node-based Workflow Canvas -->
      <WorkflowCanvas
        :nodes="nodes"
        :is-running="isRunning"
        :has-result="!!result"
        :total-latency-ms="result?.latency_ms || 0"
        :feedback-triggered="feedbackTriggered"
        :feedback-banner="feedbackBanner"
      />

      <!-- Right Panel: Explainable Evidence Chain -->
      <div class="studio-right">
        <EvidenceChainPanel :result="result" :is-running="isRunning" />
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { GitCompare, ImagePlus, Loader2, Play, RotateCcw, UploadCloud } from 'lucide-vue-next'
import { api } from '../api/client'
import WorkflowCanvas from './WorkflowCanvas.vue'
import EvidenceChainPanel from './EvidenceChainPanel.vue'

const props = defineProps({
  replayRecord: { type: Object, default: null },
})

const emit = defineEmits(['detection-complete'])

const samples = ref([])
const sampleTab = ref('all')
const activeSampleId = ref('')
const sampleImageFile = ref('')
const uploadedFile = ref(null)
const previewUrl = ref('')
const caption = ref('')
const enableFeedback = ref(true)
const isDragging = ref(false)
const isRunning = ref(false)
const compareLoading = ref(false)
const errorMsg = ref('')
const fileInput = ref(null)

const result = ref(null)
const compareResult = ref(null)
const feedbackTriggered = ref(false)
const feedbackBanner = ref('')

const nodes = reactive({
  visual_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待输入图像进行客观视觉解析', output: null },
  text_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待配文抽取时空实体与检索 Query', output: null },
  retrieval_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待 FAISS 向量库 Top-5 余弦召回', output: null },
  arbitration_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待综合三方信息输出裁决与证据链', output: null },
})

const filteredSamples = computed(() => {
  if (sampleTab.value === 'cn') return samples.value.filter((s) => s.category !== 'NewsCLIPpings 真实数据集')
  if (sampleTab.value === 'nc') return samples.value.filter((s) => s.category === 'NewsCLIPpings 真实数据集')
  return samples.value
})

const canSubmit = computed(() => Boolean(caption.value.trim() && (uploadedFile.value || sampleImageFile.value)))

function resetWorkflowState() {
  result.value = null
  compareResult.value = null
  feedbackTriggered.value = false
  feedbackBanner.value = ''
  errorMsg.value = ''
  nodes.visual_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待输入图像进行客观视觉解析', output: null }
  nodes.text_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待配文抽取时空实体与检索 Query', output: null }
  nodes.retrieval_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待 FAISS 向量库 Top-5 余弦召回', output: null }
  nodes.arbitration_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待综合三方信息输出裁决与证据链', output: null }
}

function resetForm() {
  activeSampleId.value = ''
  sampleImageFile.value = ''
  uploadedFile.value = null
  previewUrl.value = ''
  caption.value = ''
  resetWorkflowState()
}

function selectSample(s) {
  activeSampleId.value = s.id
  sampleImageFile.value = s.image_file
  uploadedFile.value = null
  previewUrl.value = s.image_url
  caption.value = s.caption
  resetWorkflowState()
}

function handleFileSelect(e) {
  const file = e.target.files?.[0]
  if (file) loadUploadedFile(file)
}

function handleDrop(e) {
  isDragging.value = false
  const file = e.dataTransfer?.files?.[0]
  if (file && file.type.startsWith('image/')) {
    loadUploadedFile(file)
  }
}

function loadUploadedFile(file) {
  uploadedFile.value = file
  sampleImageFile.value = ''
  activeSampleId.value = ''
  previewUrl.value = URL.createObjectURL(file)
  resetWorkflowState()
}

function sampleTagClass(tagType) {
  if (tagType === 'consistent') return 'badge-ok'
  if (tagType === 'inconsistent') return 'badge-danger'
  if (tagType === 'feedback' || tagType === 'insufficient') return 'badge-warn'
  return 'badge-neutral'
}

function statusBadge(s) {
  if (s === 'CONSISTENT') return 'badge-ok'
  if (s === 'INCONSISTENT') return 'badge-danger'
  return 'badge-warn'
}

function hydrateNodesFromResult(rec) {
  result.value = rec
  feedbackTriggered.value = Boolean(rec.re_retrieval_triggered)
  feedbackBanner.value = rec.re_retrieval_triggered
    ? '该任务首轮检索未达阈值，已触发单轮 Query 改写补检分支。'
    : ''

  if (rec.visual_output) {
    nodes.visual_agent = {
      status: 'completed',
      round: 1,
      latencyMs: rec.visual_output.latency_ms || 0,
      summary: `识别 ${rec.visual_output.entities?.length || 0} 个实体 · ${rec.visual_output.scene || ''}`,
      output: rec.visual_output,
    }
  }
  if (rec.text_output) {
    nodes.text_agent = {
      status: 'completed',
      round: 1,
      latencyMs: rec.text_output.latency_ms || 0,
      summary: `时空：${rec.text_output.claimed_time} / ${rec.text_output.claimed_location}`,
      output: rec.text_output,
    }
  }
  if (rec.retrieval_output) {
    const validCount = rec.retrieval_output.final_evidences?.length || 0
    nodes.retrieval_agent = {
      status: validCount > 0 ? 'completed' : 'warning',
      round: rec.retrieval_rounds || 1,
      latencyMs: rec.retrieval_output.latency_ms || 0,
      summary: validCount > 0 ? `命中 ${validCount} 条有效外部证据` : '无高于阈值的有效证据',
      output: rec.retrieval_output,
    }
  }
  if (rec.arbitration_output) {
    nodes.arbitration_agent = {
      status: rec.insufficient_evidence ? 'warning' : 'completed',
      round: rec.retrieval_rounds || 1,
      latencyMs: rec.arbitration_output.latency_ms || 0,
      summary: `裁定：${rec.arbitration_output.display_label_zh}`,
      output: rec.arbitration_output,
    }
  }
}

function buildFormData() {
  const formData = new FormData()
  formData.append('caption', caption.value.trim())
  formData.append('enable_feedback', String(enableFeedback.value))
  if (uploadedFile.value) {
    formData.append('image', uploadedFile.value)
  } else if (sampleImageFile.value) {
    formData.append('sample_image_file', sampleImageFile.value)
  }
  return formData
}

async function startDetection() {
  if (!canSubmit.value || isRunning.value) return
  resetWorkflowState()
  isRunning.value = true

  try {
    await api.detectStream(buildFormData(), (eventName, data) => {
      if (eventName === 'node_start') {
        const node = nodes[data.node_id]
        if (node) {
          node.status = 'running'
          node.round = data.round || 1
          node.summary =
            data.round > 1
              ? `执行第 ${data.round} 轮视觉特征改写补检...`
              : `${data.title} 正在处理...`
        }
      } else if (eventName === 'feedback_trigger') {
        feedbackTriggered.value = true
        feedbackBanner.value = data.reason || '首轮检索未达阈值，已触发单轮 Query 改写补检'
      } else if (eventName === 'node_complete') {
        const node = nodes[data.node_id]
        if (node) {
          node.status = data.status || 'completed'
          node.round = data.round || 1
          node.latencyMs = data.latency_ms || 0
          node.output = data.output
          if (data.node_id === 'visual_agent') {
            node.summary = `识别 ${data.output.entities?.length || 0} 个视觉实体 · ${data.output.scene || ''}`
          } else if (data.node_id === 'text_agent') {
            node.summary = `抽取时空（${data.output.claimed_time} / ${data.output.claimed_location}），生成 ${data.output.retrieval_queries?.length || 0} 条 Query`
          } else if (data.node_id === 'retrieval_agent') {
            const validCount = data.output.final_evidences?.length || 0
            node.summary =
              validCount > 0
                ? `命中 ${validCount} 条有效外部证据（共检索 ${data.output.rounds?.length || 1} 轮）`
                : `检索 ${data.output.rounds?.length || 1} 轮均无高于阈值的有效证据`
          } else if (data.node_id === 'arbitration_agent') {
            node.summary = `裁定：${data.output.display_label_zh}（置信度 ${Math.round((data.output.confidence || 0) * 100)}%）`
            if (data.output.insufficient_evidence) node.status = 'warning'
          }
        }
      } else if (eventName === 'workflow_complete') {
        result.value = data
        emit('detection-complete', data)
      } else if (eventName === 'workflow_error') {
        errorMsg.value = data.message || '检测流程发生异常'
      }
    })
  } catch (err) {
    errorMsg.value = err.message || '请求失败，请检查后端服务状态'
  } finally {
    isRunning.value = false
  }
}

async function startSideBySideCompare() {
  if (!canSubmit.value || isRunning.value) return
  resetWorkflowState()
  isRunning.value = true
  compareLoading.value = true
  nodes.visual_agent.status = 'running'
  nodes.text_agent.status = 'running'

  try {
    const res = await api.detectCompare(buildFormData())
    compareResult.value = res
    hydrateNodesFromResult(res.multi_agent)
    emit('detection-complete', res.multi_agent)
  } catch (err) {
    errorMsg.value = err.message || '同屏对比请求失败'
    resetWorkflowState()
  } finally {
    isRunning.value = false
    compareLoading.value = false
  }
}

watch(
  () => props.replayRecord,
  (rec) => {
    if (!rec) return
    resetWorkflowState()
    previewUrl.value = rec.image_url
    caption.value = rec.caption
    activeSampleId.value = ''
    sampleImageFile.value = ''
    uploadedFile.value = null
    hydrateNodesFromResult(rec)
  }
)

onMounted(async () => {
  try {
    samples.value = await api.getSamples()
    if (samples.value.length > 0 && !previewUrl.value) {
      selectSample(samples.value[0])
    }
  } catch (e) {
    console.error('Failed to load samples:', e)
  }
})
</script>

<style scoped>
.workspace-root {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.compare-banner {
  overflow: hidden;
}

.compare-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  padding: 14px 16px;
  background: #fafafa;
}

@media (max-width: 900px) {
  .compare-grid {
    grid-template-columns: 1fr;
  }
}

.cmp-col {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 12px 14px;
}

.cmp-multi {
  border-color: #93c5fd;
  background: #f8fbff;
}

.cmp-col-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.cmp-col-title {
  font-size: 13px;
  font-weight: 700;
  color: var(--text-primary);
}

.cmp-badge-group {
  display: flex;
  gap: 5px;
}

.cmp-meta {
  margin-top: 5px;
  font-size: 11px;
  color: var(--text-muted);
}

.cmp-text {
  margin: 8px 0 0;
  font-size: 12.5px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.submit-body {
  display: flex;
  flex-direction: column;
  gap: 13px;
}

.dropzone {
  position: relative;
  border: 1.5px dashed var(--border-medium);
  border-radius: 10px;
  background: var(--bg-canvas);
  min-height: 158px;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  overflow: hidden;
  transition: all 0.16s ease;
}

.dropzone:hover,
.dropzone.dragging {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.dropzone.has-img {
  border-style: solid;
  border-color: var(--border-subtle);
}

.preview-img {
  width: 100%;
  height: 170px;
  object-fit: cover;
  display: block;
}

.img-overlay-hint {
  position: absolute;
  bottom: 8px;
  right: 8px;
  background: rgba(15, 23, 42, 0.72);
  color: #fff;
  font-size: 11px;
  padding: 3px 8px;
  border-radius: 6px;
}

.dropzone-placeholder {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
  color: var(--text-muted);
  padding: 16px;
  text-align: center;
  font-size: 12.5px;
}

.option-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.switch-label {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 12.5px;
  color: var(--text-secondary);
  cursor: pointer;
}

.error-box {
  padding: 8px 10px;
  border-radius: 8px;
  background: var(--danger-soft);
  border: 1px solid var(--danger-border);
  color: var(--danger);
  font-size: 12px;
}

.action-btns {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.submit-btn {
  width: 100%;
  padding: 9px 12px;
  font-size: 13px;
}

.spin {
  animation: spin 1s linear infinite;
}

@keyframes spin {
  to {
    transform: rotate(360deg);
  }
}

.samples-section {
  border-top: 1px solid var(--border-subtle);
  padding-top: 11px;
}

.sample-tabs {
  display: flex;
  gap: 4px;
  background: var(--bg-subtle);
  padding: 3px;
  border-radius: 8px;
  margin-bottom: 9px;
}

.sample-tab {
  flex: 1;
  border: none;
  background: transparent;
  color: var(--text-secondary);
  font-size: 11.5px;
  font-weight: 600;
  padding: 5px 4px;
  border-radius: 6px;
  cursor: pointer;
  transition: all 0.14s ease;
}

.sample-tab.active {
  background: var(--bg-surface);
  color: var(--text-primary);
  box-shadow: var(--shadow-xs);
}

.sample-list {
  display: flex;
  flex-direction: column;
  gap: 7px;
  max-height: 360px;
  overflow-y: auto;
}

.sample-card {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px;
  border: 1px solid var(--border-subtle);
  border-radius: 9px;
  background: var(--bg-surface);
  cursor: pointer;
  text-align: left;
  transition: all 0.14s ease;
}

.sample-card:hover {
  border-color: var(--border-medium);
  background: #fafafa;
}

.sample-card.active {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.sample-thumb {
  width: 56px;
  height: 38px;
  border-radius: 6px;
  object-fit: cover;
  flex-shrink: 0;
}

.sample-info {
  flex: 1;
  min-width: 0;
}

.sample-name {
  display: block;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.sample-tags {
  margin-top: 3px;
}
</style>
