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
        <!-- OpenAI-compatible Custom Node Config -->
        <div class="section api-section">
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
                placeholder="例如：https://api.micuapi.ai/v1 或自定义 OpenAI 兼容节点"
              />
              <small class="hint">支持填写 OpenAI 兼容中转站、Google AI Studio（免费层）、DashScope、OpenRouter、硅基流动或本地 Ollama/vLLM 节点。</small>
            </div>

            <div>
              <label class="field-label" for="api-key-input">
                API Key
                <span v-if="hasSavedKey" class="badge badge-ok" style="margin-left: 6px">
                  已持久化保存 ({{ apiKeyMasked }})
                </span>
                <span v-else class="badge badge-warn" style="margin-left: 6px">
                  尚未配置（检测前必填）
                </span>
              </label>
              <div class="key-row">
                <input
                  id="api-key-input"
                  v-model="form.mllm_api_key"
                  :type="showKey ? 'text' : 'password'"
                  class="input mono"
                  :placeholder="hasSavedKey ? '留空保持已保存的 Key，或输入新 Key 覆盖' : 'sk-... / AIza...（本地 Ollama 节点可留空）'"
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
                placeholder="deepseek-flash / gemini-3.5-flash-lite / gpt-4o"
              />
            </div>
            <div>
              <label class="field-label" for="text-model-input">文本抽取与仲裁模型（Text LLM）</label>
              <input
                id="text-model-input"
                v-model="form.mllm_text_model"
                list="remote-model-datalist"
                class="input mono"
                placeholder="deepseek-flash / gemini-3.5-flash-lite / gpt-4o-mini"
              />
            </div>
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
              <input
                type="number"
                step="0.02"
                min="0.05"
                max="0.8"
                :value="form.rag_similarity_threshold.toFixed(2)"
                class="input mono"
                @change="onThresholdChange"
              />
            </div>
            <div>
              <label class="field-label">JSON 解析最大重试</label>
              <input type="number" min="0" max="5" v-model.number="form.agent_max_json_retries" class="input mono" />
            </div>
          </div>
        </div>
      </div>

      <div class="modal-footer">
        <span class="db-badge mono">配置已持久化存储</span>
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
import { reactive, ref, watch } from 'vue'
import { PlugZap, RefreshCw, SlidersHorizontal } from 'lucide-vue-next'
import { api } from '../api/client'

const props = defineProps({
  open: { type: Boolean, default: false },
})

const emit = defineEmits(['close', 'saved'])

const DEFAULT_PRESETS = [
  {
    id: 'micuapi',
    name: 'DeepSeek 推荐节点 (deepseek-flash)',
    api_base: 'https://api.micuapi.ai/v1',
    vision_model: 'deepseek-flash',
    text_model: 'deepseek-flash',
  },
  {
    id: 'google_ai_studio',
    name: 'Google AI Studio 免费层 (gemini-3.5-flash-lite)',
    api_base: 'https://generativelanguage.googleapis.com/v1beta/openai',
    vision_model: 'gemini-3.5-flash-lite',
    text_model: 'gemini-3.5-flash-lite',
  },
  {
    id: 'dashscope',
    name: '阿里云百炼 / 通义千问 (DashScope)',
    api_base: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    vision_model: 'qwen-vl-max',
    text_model: 'qwen-plus',
  },
  {
    id: 'openai',
    name: 'OpenAI 官方节点',
    api_base: 'https://api.openai.com/v1',
    vision_model: 'gpt-4o',
    text_model: 'gpt-4o-mini',
  },
  {
    id: 'siliconflow',
    name: '硅基流动 (SiliconFlow)',
    api_base: 'https://api.siliconflow.cn/v1',
    vision_model: 'Qwen/Qwen2.5-VL-72B-Instruct',
    text_model: 'Qwen/Qwen2.5-72B-Instruct',
  },
  {
    id: 'openrouter',
    name: 'OpenRouter 多模型聚合',
    api_base: 'https://openrouter.ai/api/v1',
    vision_model: 'openai/gpt-4o',
    text_model: 'google/gemini-2.5-flash',
  },
  {
    id: 'ollama',
    name: '本地 Ollama / vLLM (OpenAI 兼容)',
    api_base: 'http://127.0.0.1:11434/v1',
    vision_model: 'qwen2.5vl:7b',
    text_model: 'qwen2.5:7b',
  },
]

const presets = ref([...DEFAULT_PRESETS])
const hasSavedKey = ref(false)
const apiKeyMasked = ref('')
const showKey = ref(false)
const clearFlag = ref(false)

const remoteModels = ref([])
const loadingModels = ref(false)
const testing = ref(false)
const testFeedback = ref(null)
const saving = ref(false)
const saveMsg = ref('')

const form = reactive({
  llm_mode: 'live_mllm',
  mllm_api_base: 'https://api.micuapi.ai/v1',
  mllm_api_key: '',
  mllm_vision_model: 'deepseek-flash',
  mllm_text_model: 'deepseek-flash',
  rag_top_k: 5,
  rag_similarity_threshold: 0.24,
  agent_max_json_retries: 2,
})

function normalizeThreshold(val) {
  const n = Number(val)
  if (Number.isNaN(n)) return 0.24
  return Math.round(Math.min(0.8, Math.max(0.05, n)) * 100) / 100
}

function onThresholdChange(e) {
  form.rag_similarity_threshold = normalizeThreshold(e.target.value)
}

async function loadSettings() {
  const data = await api.getSettings()
  form.llm_mode = 'live_mllm'
  form.mllm_api_base = data.mllm_api_base || 'https://api.micuapi.ai/v1'
  form.mllm_api_key = ''
  form.mllm_vision_model = data.mllm_vision_model || 'deepseek-flash'
  form.mllm_text_model = data.mllm_text_model || 'deepseek-flash'
  form.rag_top_k = data.rag_top_k || 5
  form.rag_similarity_threshold = normalizeThreshold(data.rag_similarity_threshold ?? 0.24)
  form.agent_max_json_retries = data.agent_max_json_retries ?? 2
  hasSavedKey.value = data.has_api_key
  apiKeyMasked.value = data.api_key_masked || ''
  presets.value = data.provider_presets?.length ? data.provider_presets : [...DEFAULT_PRESETS]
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
      llm_mode: 'live_mllm',
      mllm_api_base: form.mllm_api_base,
      mllm_vision_model: form.mllm_vision_model,
      mllm_text_model: form.mllm_text_model,
      rag_top_k: form.rag_top_k,
      rag_similarity_threshold: normalizeThreshold(form.rag_similarity_threshold),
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
