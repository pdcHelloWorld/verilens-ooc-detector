<template>
  <div class="workspace-root">
    <!-- Optional Side-by-Side Single-Model vs Multi-Agent Comparison Strip -->
    <transition name="view-fade">
      <div v-if="compareResult" class="compare-banner panel">
        <div class="panel-header">
          <div class="cmp-banner-title-wrap">
            <h3 class="panel-title">
              <GitCompare :size="16" />
              <span>同屏对照：同基座单模型直判 vs 本文四类多智能体协同</span>
            </h3>
            <span
              v-if="activeGroundTruth"
              class="badge"
              :class="activeGroundTruth.binary === 1 ? 'badge-danger' : 'badge-ok'"
            >
              标注：{{ activeGroundTruth.label }}
            </span>
            <span v-else class="badge badge-neutral">自定义图文（无预设标注）</span>
          </div>
          <button type="button" class="btn btn-sm" @click="compareResult = null">关闭对比栏</button>
        </div>
        <div class="compare-grid">
          <div class="cmp-col cmp-single">
            <div class="cmp-col-head">
              <span class="cmp-col-title">基线：同基座单模型直判（Single-Model Direct）</span>
              <div class="cmp-badge-group">
                <span class="badge" :class="statusBadge(compareResult.single_model.display_status)">
                  {{ compareResult.single_model.display_label_zh }}
                </span>
                <span
                  v-if="activeGroundTruth"
                  class="badge"
                  :class="compareResult.single_model.binary_label === activeGroundTruth.binary ? 'badge-ok' : 'badge-danger'"
                >
                  本例：{{ compareResult.single_model.binary_label === activeGroundTruth.binary ? '判对 ✓' : '误判 ✗' }}
                </span>
              </div>
            </div>
            <div class="cmp-meta mono">
              置信度 {{ Math.round((compareResult.single_model.confidence || 0) * 100) }}% · 耗时
              {{ compareResult.single_model.latency_ms }}ms · 外部证据：无（黑盒直判）
            </div>
            <p class="cmp-text">{{ compareResult.single_model.explanation }}</p>
          </div>

          <div class="cmp-col cmp-multi">
            <div class="cmp-col-head">
              <span class="cmp-col-title">本文方案：四类多智能体 + 防泄漏 RAG 证据链</span>
              <div class="cmp-badge-group">
                <span v-if="compareResult.multi_agent.re_retrieval_triggered" class="badge badge-warn">
                  触发双通道补检
                </span>
                <span class="badge" :class="statusBadge(compareResult.multi_agent.display_status)">
                  {{ compareResult.multi_agent.arbitration_output.display_label_zh }}
                </span>
                <span
                  v-if="activeGroundTruth"
                  class="badge"
                  :class="compareResult.multi_agent.binary_label === activeGroundTruth.binary ? 'badge-ok' : 'badge-danger'"
                >
                  本例：{{ compareResult.multi_agent.binary_label === activeGroundTruth.binary ? '判对 ✓' : '误判 ✗' }}
                </span>
              </div>
            </div>
            <div class="cmp-meta mono">
              置信度 {{ Math.round((compareResult.multi_agent.confidence || 0) * 100) }}% · 耗时
              {{ compareResult.multi_agent.latency_ms }}ms · 检索 {{ compareResult.multi_agent.retrieval_rounds }} 轮 ·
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
    </transition>

    <div class="studio-grid">
      <!-- Left Panel: Preset Test-Set Asset Library (Draggable Images & Texts + Custom Upload) -->
      <aside class="panel asset-library-panel">
        <div class="panel-header">
          <h2 class="panel-title" title="从 200 条官方 NewsCLIPpings 测试池精选的 60 条演示素材">
            <Layers :size="16" />
            <span>演示素材库（{{ samples.length || 60 }} 条）</span>
          </h2>
          <div class="lib-head-actions">
            <button
              id="btn-shuffle-mix"
              type="button"
              class="btn btn-xs"
              title="从 60 条测试集中随机抽取不同样本的图片与配文进行跨样本混搭"
              :disabled="isRunning || samples.length < 2"
              @click="shuffleCrossPair"
            >
              <Shuffle :size="12" />
              随机混搭
            </button>
            <button
              type="button"
              class="btn btn-xs"
              title="清空已载入的图像与配文"
              :disabled="isRunning"
              @click="resetForm"
            >
              <RotateCcw :size="12" />
              清空
            </button>
          </div>
        </div>

        <div class="lib-body">
          <!-- Library Mode Segmented Control -->
          <div class="lib-tabs" role="tablist">
            <button
              id="tab-asset-images"
              type="button"
              role="tab"
              class="lib-tab"
              :class="{ active: libraryTab === 'images' }"
              @click="libraryTab = 'images'"
            >
              <ImageIcon :size="13" />
              <span>图片库</span>
            </button>
            <button
              id="tab-asset-texts"
              type="button"
              role="tab"
              class="lib-tab"
              :class="{ active: libraryTab === 'texts' }"
              @click="libraryTab = 'texts'"
            >
              <FileText :size="13" />
              <span>文本库</span>
            </button>
            <button
              id="tab-asset-pairs"
              type="button"
              role="tab"
              class="lib-tab"
              :class="{ active: libraryTab === 'pairs' }"
              @click="libraryTab = 'pairs'"
            >
              <Link2 :size="13" />
              <span>成对</span>
            </button>
            <button
              id="tab-asset-custom"
              type="button"
              role="tab"
              class="lib-tab"
              :class="{ active: libraryTab === 'custom' }"
              @click="libraryTab = 'custom'"
            >
              <UploadCloud :size="13" />
              <span>自定义</span>
            </button>
          </div>

          <!-- Preset Dataset Filter Bar -->
          <template v-if="libraryTab !== 'custom'">
            <div class="drag-tip-bar">
              <GripVertical :size="13" />
              <span v-if="libraryTab === 'images'">
                拖拽任意图片投入 <strong>1. 视觉理解 Agent</strong>（或点击快速载入）
              </span>
              <span v-else-if="libraryTab === 'texts'">
                拖拽任意配文投入 <strong>2. 文本抽取 Agent</strong>（或点击快速载入）
              </span>
              <span v-else>
                拖拽或点击官方 <strong>NewsCLIPpings</strong> 样例同步载入图文
              </span>
            </div>

            <div class="filter-bar">
              <div class="search-wrap">
                <Search :size="13" class="search-ico" />
                <input
                  v-model="searchKeyword"
                  type="text"
                  class="input filter-input"
                  placeholder="筛选 ID / 媒体 / 关键词..."
                />
              </div>
              <div class="cat-pills">
                <button
                  type="button"
                  class="cat-pill"
                  :class="{ active: sampleFilter === 'all' }"
                  @click="sampleFilter = 'all'"
                >
                  全部 {{ samples.length }}
                </button>
                <button
                  type="button"
                  class="cat-pill"
                  :class="{ active: sampleFilter === 'ooc' }"
                  @click="sampleFilter = 'ooc'"
                >
                  OOC {{ oocCount }}
                </button>
                <button
                  type="button"
                  class="cat-pill"
                  :class="{ active: sampleFilter === 'pristine' }"
                  @click="sampleFilter = 'pristine'"
                >
                  一致 {{ pristineCount }}
                </button>
              </div>
            </div>
          </template>

          <!-- Tab 1: Draggable Image Gallery -->
          <div v-if="libraryTab === 'images'" class="asset-scroll">
            <div class="image-grid">
              <div
                v-for="s in displayedSamples"
                :key="`img-${s.id}`"
                :data-asset-id="s.id"
                draggable="true"
                class="img-asset-card"
                :class="{
                  active: activeImageId === s.id,
                  dragging: dragState.active && dragState.kind === 'image' && dragState.sourceId === s.id,
                }"
                @dragstart="onDragStart($event, 'image', s)"
                @dragend="onDragEnd"
                @click="applyImageAsset(s)"
              >
                <div class="img-asset-thumb-wrap">
                  <img :src="s.image_url" :alt="s.id" class="img-asset-thumb" loading="lazy" draggable="false" />
                  <span class="asset-drag-handle" title="拖拽至 1. 视觉理解 Agent">
                    <GripVertical :size="11" />
                  </span>
                  <span v-if="activeImageId === s.id" class="asset-loaded-badge">
                    <Check :size="11" />
                    已载入
                  </span>
                </div>
                <div class="img-asset-foot">
                  <span class="asset-id mono">{{ s.id }}</span>
                  <span class="micro-dot" :class="s.category === 'ooc' ? 'ooc' : 'ok'" :title="s.tag"></span>
                </div>
              </div>
            </div>
            <button
              v-if="hasMoreAssets"
              type="button"
              class="btn btn-sm load-more-btn"
              @click="showAllAssets = true"
            >
              展开全部 {{ filteredSamples.length }} 条测试集图片（剩余 {{ filteredSamples.length - displayedSamples.length }} 条）
            </button>
          </div>

          <!-- Tab 2: Draggable Text Caption Library -->
          <div v-else-if="libraryTab === 'texts'" class="asset-scroll text-list">
            <div
              v-for="s in displayedSamples"
              :key="`txt-${s.id}`"
              :data-asset-id="s.id"
              draggable="true"
              class="text-asset-card"
              :class="{
                active: activeTextId === s.id,
                dragging: dragState.active && dragState.kind === 'text' && dragState.sourceId === s.id,
              }"
              @dragstart="onDragStart($event, 'text', s)"
              @dragend="onDragEnd"
              @click="applyTextAsset(s)"
            >
              <div class="text-asset-head">
                <div class="text-asset-meta">
                  <GripVertical :size="12" class="text-grip" />
                  <span class="asset-id mono">{{ s.id }}</span>
                  <span class="outlet-tag">{{ s.source }}</span>
                </div>
                <span v-if="activeTextId === s.id" class="badge badge-ok">已载入</span>
                <span v-else class="badge" :class="sampleTagClass(s.tag_type)">{{ s.tag }}</span>
              </div>
              <p class="text-asset-caption">{{ s.caption }}</p>
            </div>
            <button
              v-if="hasMoreAssets"
              type="button"
              class="btn btn-sm load-more-btn"
              @click="showAllAssets = true"
            >
              展开全部 {{ filteredSamples.length }} 条测试集配文（剩余 {{ filteredSamples.length - displayedSamples.length }} 条）
            </button>
          </div>

          <!-- Tab 3: Paired Official NewsCLIPpings Samples -->
          <div v-else-if="libraryTab === 'pairs'" class="asset-scroll pair-list">
            <div
              v-for="s in displayedSamples"
              :key="`pair-${s.id}`"
              :data-asset-id="s.id"
              draggable="true"
              class="sample-card"
              :class="{
                active: activeImageId === s.id && activeTextId === s.id,
                dragging: dragState.active && dragState.kind === 'pair' && dragState.sourceId === s.id,
              }"
              @dragstart="onDragStart($event, 'pair', s)"
              @dragend="onDragEnd"
              @click="applyPairAsset(s)"
            >
              <img :src="s.image_url" :alt="s.title" class="sample-thumb" loading="lazy" draggable="false" />
              <div class="sample-info">
                <div class="sample-top">
                  <span class="asset-id mono">{{ s.id }}</span>
                  <span class="badge" :class="sampleTagClass(s.tag_type)">{{ s.tag }}</span>
                </div>
                <div class="sample-caption-line" :title="s.caption">{{ s.caption }}</div>
              </div>
            </div>
            <button
              v-if="hasMoreAssets"
              type="button"
              class="btn btn-sm load-more-btn"
              @click="showAllAssets = true"
            >
              展开全部 {{ filteredSamples.length }} 条官方成对样例（剩余 {{ filteredSamples.length - displayedSamples.length }} 条）
            </button>
          </div>

          <!-- Tab 4: Custom Local Upload & Free Caption Input -->
          <div v-else class="custom-input-wrap">
            <div>
              <label class="field-label">上传本地待核验图片（拖拽或点击）</label>
              <div
                class="dropzone"
                :class="{ dragging: isLocalFileDragging, 'has-img': !!previewUrl }"
                @dragover.prevent="isLocalFileDragging = true"
                @dragleave.prevent="isLocalFileDragging = false"
                @drop.prevent="handleLocalDrop"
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
                  <span>拖拽本地图片到此处，或点击上传</span>
                  <small>支持 JPG / PNG / WebP · 也可直接拖入画布节点 1</small>
                </div>
                <div v-if="previewUrl" class="img-overlay-hint">点击更换本地图片</div>
              </div>
            </div>

            <div>
              <label class="field-label" for="caption-input">自定义新闻配文 / 社交文案</label>
              <textarea
                id="caption-input"
                :value="caption"
                class="textarea"
                rows="5"
                placeholder="请输入需要核查的图文配文内容，支持中文新闻或英文 NewsCLIPpings 配文..."
                @input="handleManualCaptionInput($event.target.value)"
              ></textarea>
              <small class="custom-hint">修改此处内容将实时同步至画布中的「2. 文本抽取 Agent」。</small>
            </div>
          </div>
        </div>
      </aside>

      <!-- Center Panel: Interactive Drag-and-Drop Multi-Agent Workflow Canvas -->
      <WorkflowCanvas
        :nodes="nodes"
        :api-ready="apiReady"
        :is-running="isRunning"
        :compare-loading="compareLoading"
        :can-submit="canSubmit"
        :enable-feedback="enableFeedback"
        :enable-web-search="enableWebSearch"
        :has-result="!!result"
        :total-latency-ms="result?.latency_ms || 0"
        :feedback-triggered="feedbackTriggered"
        :feedback-banner="feedbackBanner"
        :error-msg="errorMsg"
        :visual-input="visualInputInfo"
        :text-input="textInputInfo"
        :pair-status="pairStatus"
        :drag-state="dragState"
        @update:enable-feedback="enableFeedback = $event"
        @update:enable-web-search="enableWebSearch = $event"
        @drop-image-asset="applyImageAsset"
        @drop-text-asset="applyTextAsset"
        @drop-pair-asset="applyPairAsset"
        @drop-local-file="loadUploadedFile"
        @clear-image="clearImage"
        @clear-text="clearText"
        @update-caption="handleManualCaptionInput"
        @restore-pair="restoreOriginalPair"
        @start-detect="startDetection"
        @start-compare="startSideBySideCompare"
        @open-settings="$emit('open-settings')"
      />

      <!-- Right Panel: Explainable Evidence Chain -->
      <div class="studio-right">
        <EvidenceChainPanel :result="result" :is-running="isRunning" />
      </div>
    </div>

    <!-- Tactile Floating Toast -->
    <transition name="toast-slide">
      <div v-if="toast.visible" class="studio-toast" :class="toast.tone">
        <Sparkles :size="14" />
        <span>{{ toast.text }}</span>
      </div>
    </transition>
  </div>
</template>

<script setup>
import { computed, onMounted, reactive, ref, watch } from 'vue'
import {
  Check,
  FileText,
  GitCompare,
  GripVertical,
  Image as ImageIcon,
  ImagePlus,
  Layers,
  Link2,
  RotateCcw,
  Search,
  Shuffle,
  Sparkles,
  UploadCloud,
} from 'lucide-vue-next'
import { api } from '../api/client'
import WorkflowCanvas from './WorkflowCanvas.vue'
import EvidenceChainPanel from './EvidenceChainPanel.vue'

const STORAGE_KEY = 'verilens_workspace_state_v5'

const props = defineProps({
  replayRecord: { type: Object, default: null },
  apiReady: { type: Boolean, default: false },
})

const emit = defineEmits(['detection-complete', 'open-settings'])

// Preset test-set library (60 official NewsCLIPpings items from 200-sample pool)
const samples = ref([])
const libraryTab = ref('images')
const sampleFilter = ref('all')
const searchKeyword = ref('')

// Separate visual & text bindings (allowing free cross-sample mix-and-match!)
const activeImageId = ref('')
const activeImageOutlet = ref('')
const sampleImageFile = ref('')
const uploadedFile = ref(null)
const previewUrl = ref('')

const activeTextId = ref('')
const activeTextOutlet = ref('')
const caption = ref('')

const enableFeedback = ref(true)
const enableWebSearch = ref(false)
const isLocalFileDragging = ref(false)
const isRunning = ref(false)
const compareLoading = ref(false)
const errorMsg = ref('')
const fileInput = ref(null)

const result = ref(null)
const compareResult = ref(null)
const feedbackTriggered = ref(false)
const feedbackBanner = ref('')

const dragState = reactive({
  active: false,
  kind: null, // 'image' | 'text' | 'pair' | null
  sourceId: null,
})

const toast = reactive({
  visible: false,
  text: '',
  tone: '',
})
let toastTimer = null

function showToast(text, tone = '') {
  toast.text = text
  toast.tone = tone
  toast.visible = true
  if (toastTimer) clearTimeout(toastTimer)
  toastTimer = setTimeout(() => {
    toast.visible = false
  }, 2400)
}

const nodes = reactive({
  visual_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待执行盲视客观视觉解析', output: null },
  text_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待拆解时空主体与生成检索 Query', output: null },
  retrieval_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待 FAISS 向量库 Top-5 余弦召回', output: null },
  arbitration_agent: { status: 'idle', round: 1, latencyMs: 0, summary: '等待综合三方信息输出裁决与证据链', output: null },
})

const oocCount = computed(() => samples.value.filter((s) => s.category === 'ooc').length)
const pristineCount = computed(() => samples.value.filter((s) => s.category === 'pristine').length)

const showAllAssets = ref(false)
const INITIAL_ASSET_SLICE = 18

const filteredSamples = computed(() => {
  const kw = searchKeyword.value.trim().toLowerCase()
  return samples.value.filter((s) => {
    if (sampleFilter.value === 'ooc' && s.category !== 'ooc') return false
    if (sampleFilter.value === 'pristine' && s.category !== 'pristine') return false
    if (!kw) return true
    return (
      s.id.toLowerCase().includes(kw) ||
      (s.source || '').toLowerCase().includes(kw) ||
      (s.caption || '').toLowerCase().includes(kw) ||
      (s.topic || '').toLowerCase().includes(kw)
    )
  })
})

const displayedSamples = computed(() => {
  if (showAllAssets.value || searchKeyword.value.trim()) {
    return filteredSamples.value
  }
  return filteredSamples.value.slice(0, INITIAL_ASSET_SLICE)
})

const hasMoreAssets = computed(() => displayedSamples.value.length < filteredSamples.value.length)

const visualInputInfo = computed(() => ({
  previewUrl: previewUrl.value,
  sourceId: activeImageId.value || (uploadedFile.value ? uploadedFile.value.name.slice(0, 14) : ''),
  sourceOutlet: activeImageOutlet.value || (uploadedFile.value ? '本地上传' : ''),
}))

const textInputInfo = computed(() => ({
  caption: caption.value,
  sourceId: activeTextId.value || (caption.value.trim() ? '自定义' : ''),
  sourceOutlet: activeTextOutlet.value || '',
}))

const activeGroundTruth = computed(() => {
  if (activeImageId.value && activeTextId.value) {
    if (activeImageId.value === activeTextId.value) {
      const matched = samples.value.find((x) => x.id === activeImageId.value)
      if (!matched) return null
      return matched.category === 'ooc'
        ? { binary: 1, label: 'OOC 失实' }
        : { binary: 0, label: '图文一致' }
    }
    return { binary: 1, label: '跨样本混搭（理论 OOC 失实）' }
  }
  return null
})

const pairStatus = computed(() => {
  const hasImg = Boolean(uploadedFile.value || sampleImageFile.value || previewUrl.value)
  const hasTxt = Boolean(caption.value.trim())
  if (!hasImg && !hasTxt) {
    return { kind: 'empty', label: '请从左侧分别拖入图片与配文至对应 Agent' }
  }
  if (!hasImg) {
    return { kind: 'empty', label: '已载入配文，请拖入图片至「1. 视觉理解 Agent」' }
  }
  if (!hasTxt) {
    return { kind: 'empty', label: '已载入图片，请拖入配文至「2. 文本抽取 Agent」' }
  }
  if (activeImageId.value && activeTextId.value) {
    if (activeImageId.value === activeTextId.value) {
      const matched = samples.value.find((x) => x.id === activeImageId.value)
      const truthLabel = matched ? ` · 标注：${matched.tag}` : ''
      return { kind: 'matched', label: `官方原配对 · ${activeImageId.value}${truthLabel}` }
    }
    return {
      kind: 'mixed',
      label: `自由跨配对 · 图 ${activeImageId.value} × 文 ${activeTextId.value}`,
    }
  }
  return { kind: 'custom', label: '自定义图文组合已就绪' }
})

const canSubmit = computed(() => Boolean(caption.value.trim() && (uploadedFile.value || sampleImageFile.value)))

function persistWorkspaceState() {
  try {
    const safePreview = previewUrl.value && !previewUrl.value.startsWith('blob:') ? previewUrl.value : ''
    const payload = {
      activeImageId: activeImageId.value,
      activeImageOutlet: activeImageOutlet.value,
      sampleImageFile: sampleImageFile.value,
      previewUrl: safePreview,
      activeTextId: activeTextId.value,
      activeTextOutlet: activeTextOutlet.value,
      caption: caption.value,
      enableFeedback: enableFeedback.value,
      enableWebSearch: enableWebSearch.value,
      result: result.value,
      compareResult: compareResult.value,
    }
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(payload))
  } catch {
    // ignore storage quota errors
  }
}

function restoreWorkspaceState() {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return false
    const saved = JSON.parse(raw)
    if (!saved || (!saved.previewUrl && !saved.caption && !saved.result)) return false
    activeImageId.value = saved.activeImageId || ''
    activeImageOutlet.value = saved.activeImageOutlet || ''
    sampleImageFile.value = saved.sampleImageFile || ''
    previewUrl.value = saved.previewUrl || ''
    activeTextId.value = saved.activeTextId || ''
    activeTextOutlet.value = saved.activeTextOutlet || ''
    caption.value = saved.caption || ''
    if (typeof saved.enableFeedback === 'boolean') enableFeedback.value = saved.enableFeedback
    if (typeof saved.enableWebSearch === 'boolean') enableWebSearch.value = saved.enableWebSearch
    if (saved.result) {
      hydrateNodesFromResult(saved.result)
    }
    if (saved.compareResult) {
      compareResult.value = saved.compareResult
    }
    return true
  } catch {
    return false
  }
}

function formatRetrievalSummary(retOut) {
  const evs = retOut?.final_evidences || []
  const kbCnt = retOut?.kb_valid_count ?? evs.filter((e) => e.source_type !== 'live_web').length
  const webCnt = retOut?.web_valid_count ?? evs.filter((e) => e.source_type === 'live_web').length
  const rounds = retOut?.rounds?.length || 1
  if (kbCnt === 0 && webCnt === 0) {
    return `检索 ${rounds} 轮均无高于阈值的有效证据`
  }
  const parts = [`VisualNews 知识库 ${kbCnt} 条`]
  if (webCnt > 0) parts.push(`实时联网 Wikipedia ${webCnt} 条`)
  return `命中 ${parts.join(' + ')}（共 ${rounds} 轮）`
}

function resetWorkflowState() {
  result.value = null
  compareResult.value = null
  feedbackTriggered.value = false
  feedbackBanner.value = ''
  errorMsg.value = ''
  nodes.visual_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待执行盲视客观视觉解析', output: null }
  nodes.text_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待拆解时空主体与生成检索 Query', output: null }
  nodes.retrieval_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待 FAISS 向量库 Top-5 余弦召回', output: null }
  nodes.arbitration_agent = { status: 'idle', round: 1, latencyMs: 0, summary: '等待综合三方信息输出裁决与证据链', output: null }
}

function resetForm() {
  activeImageId.value = ''
  activeImageOutlet.value = ''
  sampleImageFile.value = ''
  uploadedFile.value = null
  previewUrl.value = ''
  activeTextId.value = ''
  activeTextOutlet.value = ''
  caption.value = ''
  resetWorkflowState()
  sessionStorage.removeItem(STORAGE_KEY)
  showToast('已清空工作流画布中的图文输入')
}

function clearImage() {
  activeImageId.value = ''
  activeImageOutlet.value = ''
  sampleImageFile.value = ''
  uploadedFile.value = null
  previewUrl.value = ''
  resetWorkflowState()
  persistWorkspaceState()
}

function clearText() {
  activeTextId.value = ''
  activeTextOutlet.value = ''
  caption.value = ''
  resetWorkflowState()
  persistWorkspaceState()
}

function applyImageAsset(s, silent = false) {
  if (isRunning.value) return
  activeImageId.value = s.id
  activeImageOutlet.value = s.source || ''
  sampleImageFile.value = s.image_file
  uploadedFile.value = null
  previewUrl.value = s.image_url
  resetWorkflowState()
  persistWorkspaceState()
  if (!silent) {
    showToast(`已将 ${s.id} 图片注入「1. 视觉理解 Agent」`, 'ok')
  }
}

function applyTextAsset(s, silent = false) {
  if (isRunning.value) return
  activeTextId.value = s.id
  activeTextOutlet.value = s.source || ''
  caption.value = s.caption
  resetWorkflowState()
  persistWorkspaceState()
  if (!silent) {
    showToast(`已将 ${s.id} 配文注入「2. 文本抽取 Agent」`, 'ok')
  }
}

function applyPairAsset(s, silent = false) {
  if (isRunning.value) return
  activeImageId.value = s.id
  activeImageOutlet.value = s.source || ''
  sampleImageFile.value = s.image_file
  uploadedFile.value = null
  previewUrl.value = s.image_url
  activeTextId.value = s.id
  activeTextOutlet.value = s.source || ''
  caption.value = s.caption
  resetWorkflowState()
  persistWorkspaceState()
  if (!silent) {
    showToast(`已同步载入成对样例 ${s.id}（${s.tag}）`, 'ok')
  }
}

function restoreOriginalPair() {
  const targetId = activeImageId.value || activeTextId.value
  const found = samples.value.find((s) => s.id === targetId)
  if (found) applyPairAsset(found)
}

function shuffleCrossPair() {
  if (samples.value.length < 2 || isRunning.value) return
  const list = samples.value
  const idxImg = Math.floor(Math.random() * list.length)
  let idxTxt = Math.floor(Math.random() * list.length)
  if (idxTxt === idxImg) idxTxt = (idxImg + 1) % list.length
  const imgSample = list[idxImg]
  const txtSample = list[idxTxt]
  activeImageId.value = imgSample.id
  activeImageOutlet.value = imgSample.source || ''
  sampleImageFile.value = imgSample.image_file
  uploadedFile.value = null
  previewUrl.value = imgSample.image_url
  activeTextId.value = txtSample.id
  activeTextOutlet.value = txtSample.source || ''
  caption.value = txtSample.caption
  resetWorkflowState()
  persistWorkspaceState()
  showToast(`已随机混搭：图 ${imgSample.id} × 文 ${txtSample.id}`, 'ok')
}

function onDragStart(e, kind, sample) {
  if (isRunning.value) {
    e.preventDefault()
    return
  }
  dragState.active = true
  dragState.kind = kind
  dragState.sourceId = sample.id
  if (e.dataTransfer) {
    e.dataTransfer.effectAllowed = 'copy'
    e.dataTransfer.setData('application/x-verilens', JSON.stringify({ kind, sample }))
    e.dataTransfer.setData('text/plain', kind === 'text' ? sample.caption : sample.id)
  }
}

function onDragEnd() {
  dragState.active = false
  dragState.kind = null
  dragState.sourceId = null
}

function handleManualCaptionInput(val) {
  caption.value = val
  activeTextId.value = ''
  activeTextOutlet.value = ''
  resetWorkflowState()
  persistWorkspaceState()
}

function handleFileSelect(e) {
  const file = e.target.files?.[0]
  if (file) loadUploadedFile(file)
}

function handleLocalDrop(e) {
  isLocalFileDragging.value = false
  const file = e.dataTransfer?.files?.[0]
  if (file && file.type.startsWith('image/')) {
    loadUploadedFile(file)
  }
}

function loadUploadedFile(file) {
  uploadedFile.value = file
  sampleImageFile.value = ''
  activeImageId.value = ''
  activeImageOutlet.value = ''
  previewUrl.value = URL.createObjectURL(file)
  resetWorkflowState()
  showToast(`已载入本地图片 ${file.name} 至「1. 视觉理解 Agent」`, 'ok')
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
    ? '首轮检索/对齐置信度不足，已触发双通道单轮反馈（视觉侧 Query 补检 + 定向像素复核）。'
    : ''

  if (rec.visual_output) {
    nodes.visual_agent = {
      status: 'completed',
      round: rec.re_retrieval_triggered ? 2 : 1,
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
      summary: formatRetrievalSummary(rec.retrieval_output),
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
  formData.append('enable_web_search', String(enableWebSearch.value))
  if (uploadedFile.value) {
    formData.append('image', uploadedFile.value)
  } else if (sampleImageFile.value) {
    formData.append('sample_image_file', sampleImageFile.value)
  }
  return formData
}

async function startDetection() {
  if (!props.apiReady || !canSubmit.value || isRunning.value) return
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
              ? `执行第 ${data.round} 轮双通道补检与复核...`
              : `${data.title} 正在处理...`
        }
      } else if (eventName === 'feedback_trigger') {
        feedbackTriggered.value = true
        feedbackBanner.value = data.reason || '触发双通道单轮补检闭环（视觉改写检索 + 像素定向复核）'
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
            node.summary = formatRetrievalSummary(data.output)
          } else if (data.node_id === 'arbitration_agent') {
            node.summary = `裁定：${data.output.display_label_zh}（置信度 ${Math.round((data.output.confidence || 0) * 100)}%）`
            if (data.output.insufficient_evidence) node.status = 'warning'
          }
        }
      } else if (eventName === 'workflow_complete') {
        result.value = data
        persistWorkspaceState()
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
  if (!props.apiReady || !canSubmit.value || isRunning.value) return
  errorMsg.value = ''
  isRunning.value = true
  compareLoading.value = true

  try {
    if (result.value) {
      // Reuse existing Multi-Agent result — only invoke Single-Model Direct (no duplicate history row!)
      const res = await api.detectSingle(buildFormData())
      compareResult.value = {
        single_model: res.single_model,
        multi_agent: result.value,
      }
      persistWorkspaceState()
    } else {
      resetWorkflowState()
      nodes.visual_agent.status = 'running'
      nodes.text_agent.status = 'running'
      const res = await api.detectCompare(buildFormData())
      compareResult.value = res
      hydrateNodesFromResult(res.multi_agent)
      persistWorkspaceState()
      emit('detection-complete', res.multi_agent)
    }
  } catch (err) {
    errorMsg.value = err.message || '同屏对比请求失败'
    if (!result.value) resetWorkflowState()
  } finally {
    isRunning.value = false
    compareLoading.value = false
  }
}

watch([enableFeedback, enableWebSearch], () => {
  persistWorkspaceState()
})

watch(
  () => props.replayRecord,
  (rec) => {
    if (!rec) return
    resetWorkflowState()
    previewUrl.value = rec.image_url
    caption.value = rec.caption
    activeImageId.value = ''
    activeImageOutlet.value = '历史回放'
    activeTextId.value = ''
    activeTextOutlet.value = '历史回放'
    sampleImageFile.value = ''
    uploadedFile.value = null
    hydrateNodesFromResult(rec)
    persistWorkspaceState()
  }
)

onMounted(async () => {
  try {
    samples.value = await api.getSamples(60)
    const restored = restoreWorkspaceState()
    if (!restored && samples.value.length > 0 && !previewUrl.value) {
      applyPairAsset(samples.value[0], true)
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

.cmp-banner-title-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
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

/* Left Asset Library Panel */
.asset-library-panel {
  overflow: hidden;
}

.lib-head-actions {
  display: flex;
  align-items: center;
  gap: 6px;
}

.lib-body {
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.lib-tabs {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 3px;
  background: var(--bg-subtle);
  padding: 3px;
  border-radius: 9px;
}

.lib-tab {
  border: none;
  background: transparent;
  color: var(--text-secondary);
  font-size: 11.5px;
  font-weight: 600;
  padding: 6px 4px;
  border-radius: 7px;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  transition: all 0.16s var(--ease-out);
}

.lib-tab:hover {
  color: var(--text-primary);
}

.lib-tab.active {
  background: var(--bg-surface);
  color: var(--text-primary);
  box-shadow: var(--shadow-xs);
}

.drag-tip-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 7px 9px;
  border-radius: 8px;
  background: #f8fafc;
  border: 1px solid var(--border-subtle);
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.4;
}

.drag-tip-bar strong {
  color: var(--text-primary);
}

.filter-bar {
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.search-wrap {
  position: relative;
}

.search-ico {
  position: absolute;
  left: 9px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--text-muted);
  pointer-events: none;
}

.filter-input {
  padding: 6px 10px 6px 28px;
  font-size: 12px;
}

.cat-pills {
  display: flex;
  gap: 5px;
}

.cat-pill {
  flex: 1;
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  color: var(--text-secondary);
  font-size: 11px;
  font-weight: 600;
  padding: 4px 6px;
  border-radius: 7px;
  cursor: pointer;
  transition: all 0.15s ease;
}

.cat-pill:hover {
  border-color: var(--border-medium);
  color: var(--text-primary);
}

.cat-pill.active {
  background: var(--text-primary);
  border-color: var(--text-primary);
  color: #ffffff;
}

.asset-scroll {
  max-height: 585px;
  overflow-y: auto;
  padding-right: 2px;
}

/* Draggable Image Grid */
.image-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.img-asset-card {
  border: 1.5px solid var(--border-subtle);
  border-radius: 10px;
  background: var(--bg-surface);
  overflow: hidden;
  cursor: grab;
  transition: transform 0.18s var(--ease-out), border-color 0.18s ease, box-shadow 0.18s ease,
    opacity 0.15s ease;
  user-select: none;
}

.img-asset-card:hover {
  border-color: var(--accent);
  transform: translateY(-2px);
  box-shadow: var(--shadow-sm);
}

.img-asset-card:active {
  cursor: grabbing;
}

.img-asset-card.active {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15);
}

.img-asset-card.dragging {
  opacity: 0.45;
  transform: scale(0.96);
}

.img-asset-thumb-wrap {
  position: relative;
  aspect-ratio: 16 / 10;
  background: var(--bg-subtle);
  overflow: hidden;
}

.img-asset-thumb {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
  transition: transform 0.25s var(--ease-out);
}

.img-asset-card:hover .img-asset-thumb {
  transform: scale(1.04);
}

.asset-drag-handle {
  position: absolute;
  top: 5px;
  left: 5px;
  width: 20px;
  height: 20px;
  border-radius: 5px;
  background: rgba(15, 23, 42, 0.62);
  color: #ffffff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  backdrop-filter: blur(4px);
}

.asset-loaded-badge {
  position: absolute;
  bottom: 5px;
  right: 5px;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 2px 6px;
  border-radius: 999px;
  background: rgba(37, 99, 235, 0.92);
  color: #ffffff;
  font-size: 10px;
  font-weight: 600;
}

.img-asset-foot {
  padding: 6px 8px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
}

.asset-id {
  font-size: 11px;
  font-weight: 700;
  color: var(--text-primary);
}

.micro-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex-shrink: 0;
}

.micro-dot.ooc {
  background: var(--danger);
}

.micro-dot.ok {
  background: var(--ok);
}

/* Draggable Text List */
.text-list,
.pair-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.text-asset-card {
  border: 1.5px solid var(--border-subtle);
  border-radius: 10px;
  padding: 9px 10px;
  background: var(--bg-surface);
  cursor: grab;
  transition: transform 0.18s var(--ease-out), border-color 0.18s ease, box-shadow 0.18s ease,
    opacity 0.15s ease;
  user-select: none;
}

.text-asset-card:hover {
  border-color: var(--ok);
  transform: translateY(-1px);
  box-shadow: var(--shadow-sm);
}

.text-asset-card:active {
  cursor: grabbing;
}

.text-asset-card.active {
  border-color: var(--ok);
  background: #f4fdf9;
  box-shadow: 0 0 0 2px rgba(5, 150, 105, 0.12);
}

.text-asset-card.dragging {
  opacity: 0.45;
  transform: scale(0.97);
}

.text-asset-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 5px;
}

.text-asset-meta {
  display: flex;
  align-items: center;
  gap: 5px;
  min-width: 0;
}

.text-grip {
  color: var(--text-muted);
  flex-shrink: 0;
}

.outlet-tag {
  font-size: 10px;
  font-weight: 600;
  color: var(--text-muted);
  background: var(--bg-subtle);
  padding: 1px 5px;
  border-radius: 4px;
}

.text-asset-caption {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.48;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

/* Paired Sample Cards */
.sample-card {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 8px;
  border: 1.5px solid var(--border-subtle);
  border-radius: 10px;
  background: var(--bg-surface);
  cursor: grab;
  text-align: left;
  transition: transform 0.18s var(--ease-out), border-color 0.18s ease, box-shadow 0.18s ease;
}

.sample-card:hover {
  border-color: var(--accent);
  transform: translateY(-1px);
  box-shadow: var(--shadow-sm);
}

.sample-card.active {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.sample-card.dragging {
  opacity: 0.45;
}

.sample-thumb {
  width: 60px;
  height: 44px;
  border-radius: 7px;
  object-fit: cover;
  flex-shrink: 0;
}

.sample-info {
  flex: 1;
  min-width: 0;
}

.sample-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 3px;
}

.sample-caption-line {
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.38;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

/* Custom Tab */
.custom-input-wrap {
  display: flex;
  flex-direction: column;
  gap: 13px;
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
  transition: all 0.18s var(--ease-out);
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
  background: rgba(15, 23, 42, 0.75);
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

.custom-hint {
  display: block;
  margin-top: 5px;
  font-size: 11px;
  color: var(--text-muted);
}

.load-more-btn {
  width: 100%;
  margin-top: 10px;
  background: #f8fafc;
  color: var(--text-secondary);
  border-style: dashed;
}

.load-more-btn:hover {
  color: var(--accent);
  border-color: var(--accent);
  background: var(--accent-soft);
}
</style>
