<template>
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
            placeholder="请输入需要核查的图文配文内容，例如时间、地点与事件声明..."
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

        <button
          id="btn-start-detect"
          type="button"
          class="btn btn-primary submit-btn"
          :disabled="isRunning || !canSubmit"
          @click="startDetection"
        >
          <Play v-if="!isRunning" :size="15" />
          <Loader2 v-else :size="15" class="spin" />
          <span>{{ isRunning ? '多智能体核查执行中...' : '启动多智能体检测' }}</span>
        </button>

        <!-- Curated Built-in Samples -->
        <div class="samples-section">
          <div class="samples-title">内置典型演示样例（一键载入）</div>
          <div class="sample-list">
            <button
              v-for="s in samples"
              :key="s.id"
              type="button"
              class="sample-card"
              :class="{ active: activeSampleId === s.id }"
              @click="selectSample(s)"
            >
              <img :src="s.image_url" :alt="s.title" class="sample-thumb" />
              <div class="sample-info">
                <div class="sample-top">
                  <span class="sample-name">{{ s.title }}</span>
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
</template>

<script setup>
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { ImagePlus, Loader2, Play, RotateCcw, UploadCloud } from 'lucide-vue-next'
import { api } from '../api/client'
import WorkflowCanvas from './WorkflowCanvas.vue'
import EvidenceChainPanel from './EvidenceChainPanel.vue'

const props = defineProps({
  replayRecord: { type: Object, default: null },
})

const emit = defineEmits(['detection-complete'])

const samples = ref([])
const activeSampleId = ref('')
const sampleImageFile = ref('')
const uploadedFile = ref(null)
const previewUrl = ref('')
const caption = ref('')
const enableFeedback = ref(true)
const isDragging = ref(false)
const isRunning = ref(false)
const errorMsg = ref('')
const fileInput = ref(null)

const result = ref(null)
const feedbackTriggered = ref(false)
const feedbackBanner = ref('')

const nodes = reactive({
  visual_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待输入图像进行客观视觉解析', output: null },
  text_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待配文抽取时空实体与检索 Query', output: null },
  retrieval_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待 FAISS 向量库 Top-5 余弦召回', output: null },
  arbitration_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待综合三方信息输出裁决与证据链', output: null },
})

const canSubmit = computed(() => Boolean(caption.value.trim() && (uploadedFile.value || sampleImageFile.value)))

function resetWorkflowState() {
  result.value = null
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

async function startDetection() {
  if (!canSubmit.value || isRunning.value) return
  resetWorkflowState()
  isRunning.value = true

  const formData = new FormData()
  formData.append('caption', caption.value.trim())
  formData.append('enable_feedback', String(enableFeedback.value))
  if (uploadedFile.value) {
    formData.append('image', uploadedFile.value)
  } else if (sampleImageFile.value) {
    formData.append('sample_image_file', sampleImageFile.value)
  }

  try {
    await api.detectStream(formData, (eventName, data) => {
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

// Replay a historical MySQL record directly into the studio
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
    result.value = rec
    feedbackTriggered.value = Boolean(rec.re_retrieval_triggered)
    feedbackBanner.value = rec.re_retrieval_triggered
      ? '历史回放：该任务执行过程中触发了单轮 Query 改写补检分支。'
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
.submit-body {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.dropzone {
  position: relative;
  border: 1.5px dashed var(--border-medium);
  border-radius: 10px;
  background: var(--bg-canvas);
  min-height: 164px;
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
  height: 176px;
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

.dropzone-placeholder small {
  font-size: 11px;
  color: var(--text-muted);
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

.submit-btn {
  width: 100%;
  padding: 10px 14px;
  font-size: 13.5px;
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
  padding-top: 12px;
}

.samples-title {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 8px;
}

.sample-list {
  display: flex;
  flex-direction: column;
  gap: 7px;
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
  width: 58px;
  height: 40px;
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
