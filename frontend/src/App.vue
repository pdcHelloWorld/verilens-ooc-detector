<template>
  <div class="app-shell">
    <!-- Top Header Navigation -->
    <header class="topbar">
      <div class="brand">
        <div class="brand-mark">
          <ScanSearch :size="18" />
        </div>
        <div class="brand-text">
          <h1>VeriLens 图文失实检测系统</h1>
          <span>基于多智能体协作与防泄漏 RAG 证据链 · V5.1</span>
        </div>
      </div>

      <nav class="nav-tabs" aria-label="主导航">
        <button
          v-for="tab in tabs"
          :key="tab.id"
          type="button"
          class="nav-tab"
          :class="{ active: activeTab === tab.id }"
          @click="activeTab = tab.id"
        >
          <component :is="tab.icon" :size="14" />
          <span>{{ tab.label }}</span>
        </button>
      </nav>

      <div class="topbar-actions">
        <button
          id="btn-open-settings"
          type="button"
          class="mode-pill"
          :class="{ 'mode-pill-warn': !runtimeSettings?.live_mllm_ready }"
          @click="settingsOpen = true"
        >
          <span class="mode-dot" :class="runtimeSettings?.live_mllm_ready ? 'live' : 'unready'"></span>
          <span>
            {{
              runtimeSettings?.live_mllm_ready
                ? runtimeSettings?.mllm_vision_model === runtimeSettings?.mllm_text_model
                  ? `API 已就绪 · ${runtimeSettings?.mllm_text_model || 'deepseek-flash'}`
                  : `API 已就绪 · ${runtimeSettings?.mllm_vision_model || 'VLM'} / ${runtimeSettings?.mllm_text_model || 'LLM'}`
                : '未配置 API Key（点击配置）'
            }}
          </span>
          <Settings :size="13" />
        </button>
      </div>
    </header>

    <!-- Active View -->
    <main class="main-workspace">
      <div v-show="activeTab === 'workspace'" class="animate-fade-up">
        <DetectionWorkspace
          :replay-record="replayRecord"
          :api-ready="Boolean(runtimeSettings?.live_mllm_ready)"
          @open-settings="settingsOpen = true"
          @detection-complete="handleDetectionComplete"
        />
      </div>
      <transition name="view-fade" mode="out-in">
        <KnowledgeBaseView v-if="activeTab === 'knowledge'" key="knowledge" />
        <BenchmarkView
          v-else-if="activeTab === 'benchmark'"
          key="benchmark"
          :api-ready="Boolean(runtimeSettings?.live_mllm_ready)"
          @open-settings="settingsOpen = true"
        />
        <HistoryView
          v-else-if="activeTab === 'history'"
          key="history"
          ref="historyRef"
          @replay-record="handleReplayRecord"
        />
      </transition>
    </main>

    <!-- Custom OpenAI-compatible API & RAG Config Modal -->
    <SettingsModal
      :open="settingsOpen"
      @close="settingsOpen = false"
      @saved="handleSettingsSaved"
    />
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import { BarChart3, Database, History, ScanSearch, Settings, Workflow } from 'lucide-vue-next'
import { api } from './api/client'
import DetectionWorkspace from './components/DetectionWorkspace.vue'
import KnowledgeBaseView from './components/KnowledgeBaseView.vue'
import BenchmarkView from './components/BenchmarkView.vue'
import HistoryView from './components/HistoryView.vue'
import SettingsModal from './components/SettingsModal.vue'

const tabs = [
  { id: 'workspace', label: '检测工作台', icon: Workflow },
  { id: 'knowledge', label: 'RAG 知识库', icon: Database },
  { id: 'benchmark', label: '对比与消融评测', icon: BarChart3 },
  { id: 'history', label: '检测历史', icon: History },
]

const activeTab = ref('workspace')
const settingsOpen = ref(false)
const runtimeSettings = ref(null)
const replayRecord = ref(null)
const historyRef = ref(null)

async function fetchSettings() {
  try {
    runtimeSettings.value = await api.getSettings()
  } catch (e) {
    console.error('Failed to fetch settings:', e)
  }
}

function handleSettingsSaved(updated) {
  runtimeSettings.value = updated
}

function handleDetectionComplete() {
  historyRef.value?.loadRecords?.()
}

function handleReplayRecord(fullRecord) {
  replayRecord.value = { ...fullRecord }
  activeTab.value = 'workspace'
}

onMounted(fetchSettings)
</script>
