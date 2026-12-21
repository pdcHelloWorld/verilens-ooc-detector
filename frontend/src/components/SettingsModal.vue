<template>
  <transition name="modal-fade">
    <div v-if="open" class="modal-backdrop" @click.self="$emit('close')">
      <div class="modal-card">
        <div class="panel-header">
          <h3 class="panel-title">
            <SlidersHorizontal :size="16" />
            <span>模型节点与系统参数配置（兼容自定义 OpenAI 接口）</span>
          </h3>
          <button type="button" class="btn btn-sm" @click="$emit('close')">关闭</button>
        </div>

      <div class="panel-body modal-body">
        <!-- Execution Mode Toggle -->
        <div class="section">
          <label class="field-label">推理引擎模式</label>
          <div class="mode-cards">
            <button
              type="button"
              class="mode-card"
              :class="{ active: form.llm_mode === 'local_engine' }"
              @click="form.llm_mode = 'local_engine'"
            >
              <strong>本地免 Key 智能引擎</strong>
              <span>零费用离线运行，真实执行 FAISS 检索、单轮补检与三维度仲裁，适合演示与调试</span>
            </button>
            <button
              type="button"
              class="mode-card"
              :class="{ active: form.llm_mode === 'live_mllm' }"
              @click="form.llm_mode = 'live_mllm'"
            >
              <strong>自定义 OpenAI 兼容 MLLM API</strong>
              <span>支持填写任意 OpenAI 协议节点、Base URL、API Key 与视觉/文本模型</span>
            </button>
          </div>
        </div>

        <!-- OpenAI-compatible Custom Node Config -->
        <div class="section api-section" :class="{ dimmed: form.llm_mode !== 'live_mllm' }">
          <div class="section-head">
            <label class="field-label" style="margin: 0">快捷节点预设（点击自动填充 Base URL）</label>
          </div>
          <div class="preset-chips">
            <button
              v-for="p in presets"
              :key="p.id"
              type="button"
              class="preset-chip"
              @click="applyPreset(p)"
            >
              {{ p.name }}
            </button>
          </div>

          <div class="field-grid-1">
            <div>
              <label class="field-label" for="api-base-input">API Base URL（OpenAI 兼容地址）</label>
              <input
                id="api-base-input"
                v-model="form.mllm_api_base"
                class="input mono"
                placeholder="例如：https://api.openai.com/v1 或 https://your-relay.com/v1"
              />
              <small class="hint">支持填写任意 OpenAI 兼容中转站、DashScope、OpenRouter、硅基流动或本地 Ollama/vLLM 节点。</small>
            </div>

            <div>
              <label class="field-label" for="api-key-input">
                API Key
                <span v-if="hasSavedKey" class="badge badge-ok" style="margin-left: 6px">
                  已持久化保存 ({{ apiKeyMasked }})
                </span>
              </label>
              <div class="key-row">
                <input
                  id="api-key-input"
                  v-model="form.mllm_api_key"
                  :type="showKey ? 'text' : 'password'"
                  class="input mono"
                  :placeholder="hasSavedKey ? '留空保持已保存的 Key，或输入新 Key 覆盖' : 'sk-...（本地 Ollama 节点可留空）'"
                />
                <button type="button" class="btn btn-sm" @click="showKey = !showKey">
                  {{ showKey ? '隐藏' : '显示' }}
                </button>
                <button v-if="hasSavedKey" type="button" class="btn btn-sm btn-danger-ghost" @click="clearKey">
                  清除
                </button>
              </div>
            </div>
          </div>

          <!-- Remote /models fetch + Model Inputs -->
          <div class="model-toolbar">
            <span class="field-label" style="margin: 0">视觉理解模型 & 文本/仲裁模型（支持自由填写或远端拉取）</span>
            <button type="button" class="btn btn-sm" :disabled="loadingModels" @click="fetchRemoteModels">
              <RefreshCw :size="12" :class="{ spin: loadingModels }" />
              {{ loadingModels ? '拉取中...' : '拉取远端 /models' }}
            </button>
          </div>

          <div v-if="remoteModels.length" class="remote-hint">
            已从节点拉取 {{ remoteModels.length }} 个模型，可在下方下拉框直接选择或手动输入。
          </div>

          <div class="field-grid-2">
            <div>
              <label class="field-label" for="vision-model-input">视觉理解模型（Vision MLLM）</label>
              <input
                id="vision-model-input"
                v-model="form.mllm_vision_model"
                list="remote-model-datalist"
                class="input mono"
                placeholder="glm-4.6v-flash / qwen-vl-max / gpt-4o"
              />
            </div>
            <div>
              <label class="field-label" for="text-model-input">文本抽取与仲裁模型（Text LLM）</label>
              <input
                id="text-model-input"
                v-model="form.mllm_text_model"
                list="remote-model-datalist"
                class="input mono"
                placeholder="glm-4.7-flash / qwen-plus / gpt-4o-mini"
              />
            </div>
          </div>
          <div v-if="isBigModelTextOnlyVision" class="bigmodel-warn">
            提示：智谱 <code>glm-4.7-flash</code> 官方输入模态为纯文本（不支持直接传图），系统在识图调用时会自动兜底切换为同系列免费视觉模型 <code>glm-4.6v-flash</code>（共用同一 API Key）。
          </div>
          <div v-else-if="isBigModelNode" class="bigmodel-tip">
            已内置智谱 BigModel 思考模式适配（<code>thinking.type=enabled</code> + 8192 令牌预算）：推荐 <code>glm-4.6v-flash</code> 负责识图、<code>glm-4.7-flash</code> 负责文本与仲裁，两者均免费且共用同一 API Key。
          </div>
          <datalist id="remote-model-datalist">
            <option v-for="m in remoteModels" :key="m" :value="m" />
          </datalist>

          <!-- Test Connection Bar -->
          <div class="test-bar">
            <button type="button" class="btn btn-sm" :disabled="testing" @click="runTestConnection">
              <PlugZap :size="13" />
              {{ testing ? '测试连通性中...' : '测试 API 节点连通性' }}
            </button>
            <span v-if="testFeedback" class="test-msg" :class="testFeedback.ok ? 'ok' : 'err'">
              {{ testFeedback.message }}
            </span>
          </div>
        </div>

        <!-- RAG & Agent Hyperparameters -->
        <div class="section">
          <label class="field-label">RAG 检索与多智能体控制参数</label>
          <div class="field-grid-3">
            <div>
              <label class="field-label">Top-K 召回数</label>
              <input type="number" min="1" max="15" v-model.number="form.rag_top_k" class="input mono" />
            </div>
            <div>
              <label class="field-label">余弦相似度阈值</label>
              <input type="number" step="0.02" min="0.05" max="0.8" v-model.number="form.rag_similarity_threshold" class="input mono" />
            </div>
            <div>
              <label class="field-label">JSON 解析最大重试</label>
              <input type="number" min="0" max="5" v-model.number="form.agent_max_json_retries" class="input mono" />
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <span class="db-badge mono">持久化存储：{{ activeDbBackend.toUpperCase() }}</span>
        <div class="footer-btns">
          <span v-if="saveMsg" class="save-msg">{{ saveMsg }}</span>
          <button type="button" class="btn" @click="$emit('close')">取消</button>
          <button type="button" class="btn btn-primary" :disabled="saving" @click="saveConfig">
            {{ saving ? '保存中...' : '保存并生效' }}
          </button>
        </div>
      </div>
      </div>
    </div>
  </transition>
</template>

<script setup>
import { computed, reactive, ref, watch } from 'vue'
import { PlugZap, RefreshCw, SlidersHorizontal } from 'lucide-vue-next'
import { api } from '../api/client'

const props = defineProps({
  open: { type: Boolean, default: false },
})

const emit = defineEmits(['close', 'saved'])

const DEFAULT_PRESETS = [
  {
    id: 'bigmodel',
    name: '智谱 BigModel 免费 (GLM-4.6V-Flash + GLM-4.7-Flash)',
    api_base: 'https://open.bigmodel.cn/api/paas/v4',
    vision_model: 'glm-4.6v-flash',
    text_model: 'glm-4.7-flash',
  },
  {
    id: 'micuapi',
    name: 'MicuAPI 中转节点 (deepseek-flash)',
    api_base: 'https://www.micuapi.ai/v1',
    vision_model: 'deepseek-flash',
    text_model: 'deepseek-flash',
  },
  {
    id: 'dashscope',
    name: '阿里云百炼 / 通义千问 (DashScope)',
    api_base: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    vision_model: 'qwen-vl-max',
    text_model: 'qwen-plus',
  },
]

const presets = ref([...DEFAULT_PRESETS])
const hasSavedKey = ref(false)
const apiKeyMasked = ref('')
const activeDbBackend = ref('mysql')
const showKey = ref(false)
const clearFlag = ref(false)

const remoteModels = ref([])
const loadingModels = ref(false)
const testing = ref(false)
const testFeedback = ref(null)
const saving = ref(false)
const saveMsg = ref('')

const form = reactive({
  llm_mode: 'local_engine',
  mllm_api_base: 'https://open.bigmodel.cn/api/paas/v4',
  mllm_api_key: '',
  mllm_vision_model: 'glm-4.6v-flash',
  mllm_text_model: 'glm-4.7-flash',
  rag_top_k: 5,
  rag_similarity_threshold: 0.24,
  agent_max_json_retries: 2,
})

const BIGMODEL_TEXT_ONLY = new Set([
  'glm-4.7-flash',
  'glm-4.7',
  'glm-4.6',
  'glm-4.5-flash',
  'glm-4.5-air',
  'glm-4.5-airx',
  'glm-4.5',
  'glm-4-flash',
  'glm-4-plus',
  'glm-4-air',
])

const isBigModelNode = computed(() =>
  (form.mllm_api_base || '').toLowerCase().includes('open.bigmodel.cn')
)

const isBigModelTextOnlyVision = computed(
  () =>
    isBigModelNode.value &&
    BIGMODEL_TEXT_ONLY.has((form.mllm_vision_model || '').trim().toLowerCase())
)

async function loadSettings() {
  const data = await api.getSettings()
  form.llm_mode = data.llm_mode
  form.mllm_api_base = data.mllm_api_base
  form.mllm_api_key = ''
  form.mllm_vision_model = data.mllm_vision_model
  form.mllm_text_model = data.mllm_text_model
  form.rag_top_k = data.rag_top_k
  form.rag_similarity_threshold = data.rag_similarity_threshold
  form.agent_max_json_retries = data.agent_max_json_retries
  hasSavedKey.value = data.has_api_key
  apiKeyMasked.value = data.api_key_masked || ''
  activeDbBackend.value = data.active_db_backend || 'mysql'
  presets.value = data.provider_presets || []
  clearFlag.value = false
  testFeedback.value = null
  saveMsg.value = ''
}

watch(
  () => props.open,
  (val) => {
    if (val) loadSettings()
  }
)

function applyPreset(p) {
  form.llm_mode = 'live_mllm'
  form.mllm_api_base = p.api_base
  form.mllm_vision_model = p.vision_model
  form.mllm_text_model = p.text_model
  testFeedback.value = null
}

function clearKey() {
  form.mllm_api_key = ''
  hasSavedKey.value = false
  apiKeyMasked.value = ''
  clearFlag.value = true
}

async function fetchRemoteModels() {
  loadingModels.value = true
  testFeedback.value = null
  try {
    const res = await api.listRemoteModels({
      mllm_api_base: form.mllm_api_base,
      mllm_api_key: form.mllm_api_key || undefined,
    })
    remoteModels.value = res.models || []
    testFeedback.value = { ok: res.ok, message: res.message }
  } catch (e) {
    testFeedback.value = { ok: false, message: e.message }
  } finally {
    loadingModels.value = false
  }
}

async function runTestConnection() {
  testing.value = true
  testFeedback.value = null
  try {
    const res = await api.testConnection({
      mllm_api_base: form.mllm_api_base,
      mllm_api_key: form.mllm_api_key || undefined,
      mllm_text_model: form.mllm_text_model,
    })
    testFeedback.value = res
  } catch (e) {
    testFeedback.value = { ok: false, message: e.message }
  } finally {
    testing.value = false
  }
}

async function saveConfig() {
  saving.value = true
  saveMsg.value = ''
  try {
    const payload = {
      llm_mode: form.llm_mode,
      mllm_api_base: form.mllm_api_base,
      mllm_vision_model: form.mllm_vision_model,
      mllm_text_model: form.mllm_text_model,
      rag_top_k: form.rag_top_k,
      rag_similarity_threshold: form.rag_similarity_threshold,
      agent_max_json_retries: form.agent_max_json_retries,
    }
    if (clearFlag.value && !form.mllm_api_key) {
      payload.mllm_api_key = '__CLEAR__'
    } else if (form.mllm_api_key.trim()) {
      payload.mllm_api_key = form.mllm_api_key.trim()
    }
    const updated = await api.updateSettings(payload)
    emit('saved', updated)
    emit('close')
  } catch (e) {
    saveMsg.value = e.message
  } finally {
    saving.value = false
  }
}
</script>

<style scoped>
.modal-body {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.section {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.api-section {
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 13px;
  background: #fafbfc;
  transition: opacity 0.2s ease;
}

.api-section.dimmed {
  opacity: 0.72;
}

.mode-cards {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

@media (max-width: 600px) {
  .mode-cards {
    grid-template-columns: 1fr;
  }
}

.mode-card {
  text-align: left;
  padding: 11px 12px;
  border-radius: 10px;
  border: 1.5px solid var(--border-subtle);
  background: var(--bg-surface);
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 4px;
  transition: all 0.15s ease;
}

.mode-card strong {
  font-size: 13px;
  color: var(--text-primary);
}

.mode-card span {
  font-size: 11.5px;
  color: var(--text-muted);
  line-height: 1.45;
}

.mode-card.active {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.preset-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.preset-chip {
  font-size: 11.5px;
  padding: 4px 9px;
  border-radius: 7px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.14s ease;
}

.preset-chip:hover {
  border-color: var(--accent);
  color: var(--accent);
}

.field-grid-1 {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.field-grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}

.field-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
}

.hint {
  display: block;
  margin-top: 4px;
  font-size: 11px;
  color: var(--text-muted);
}

.key-row {
  display: flex;
  gap: 6px;
}

.model-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.remote-hint {
  font-size: 11.5px;
  color: var(--ok);
}

.bigmodel-tip {
  font-size: 11.5px;
  line-height: 1.5;
  padding: 8px 10px;
  border-radius: 8px;
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  color: #1e40af;
}

.bigmodel-warn {
  font-size: 11.5px;
  line-height: 1.5;
  padding: 8px 10px;
  border-radius: 8px;
  background: #fffbeb;
  border: 1px solid #fcd34d;
  color: #92400e;
}

.bigmodel-tip code,
.bigmodel-warn code {
  font-family: var(--font-mono, monospace);
  font-size: 11px;
  padding: 1px 4px;
  border-radius: 4px;
  background: rgba(0, 0, 0, 0.06);
}

.test-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.test-msg {
  font-size: 12px;
}

.test-msg.ok {
  color: var(--ok);
}

.test-msg.err {
  color: var(--danger);
}

.modal-footer {
  padding: 12px 16px;
  border-top: 1px solid var(--border-subtle);
  background: #fafafa;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.db-badge {
  font-size: 11px;
  color: var(--text-muted);
}

.footer-btns {
  display: flex;
  align-items: center;
  gap: 8px;
}

.save-msg {
  font-size: 12px;
  color: var(--danger);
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
