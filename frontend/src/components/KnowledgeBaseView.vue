<template>
  <div class="kb-layout">
    <!-- Top Anti-Leakage Audit Banner -->
    <div class="audit-banner" :class="{ ok: stats?.anti_leakage_passed }">
      <div class="audit-left">
        <ShieldCheck :size="18" />
        <div>
          <strong>防同源泄漏知识库核查：{{ stats?.anti_leakage_passed ? '已通过（0 重叠）' : '待核查' }}</strong>
          <div class="audit-sub">
            FAISS 余弦向量库已索引 <strong>{{ stats?.kb_total_articles || 0 }}</strong> 条 VisualNews 训练集档案（维度
            <span class="mono">{{ stats?.faiss_vector_dim || 0 }}</span>），与隔离校验集
            {{ stats?.eval_total_samples || 220 }} 条（含 {{ stats?.eval_test_samples || 200 }} 条测试池 +
            {{ stats?.eval_val_samples || 20 }} 条验证集）文章 ID 交集 =
            <span class="mono">{{ stats?.article_id_overlap_count ?? 0 }}</span>、图像 ID 交集 =
            <span class="mono">{{ stats?.image_id_overlap_count ?? 0 }}</span>
          </div>
        </div>
      </div>
      <button type="button" class="btn btn-primary btn-sm" @click="showAddForm = !showAddForm">
        <Plus :size="14" />
        {{ showAddForm ? '收起录入表单' : '新增核查档案' }}
      </button>
    </div>

    <!-- Add Article Form -->
    <div v-if="showAddForm" class="panel">
      <div class="panel-header">
        <h3 class="panel-title">录入新的外部新闻事实档案（仅允许 train 分割入库）</h3>
      </div>
      <div class="panel-body add-grid">
        <div>
          <label class="field-label">新闻标题 *</label>
          <input v-model="newArt.title" class="input" placeholder="例如：2025年某地气象部门通报台风登陆实况" />
        </div>
        <div class="add-row-2">
          <div>
            <label class="field-label">事件日期</label>
            <input v-model="newArt.publish_date" class="input" placeholder="2025-08-20" />
          </div>
          <div>
            <label class="field-label">发生地点</label>
            <input v-model="newArt.location" class="input" placeholder="中国广东省广州市" />
          </div>
          <div>
            <label class="field-label">权威出处</label>
            <input v-model="newArt.source_outlet" class="input" placeholder="新华社 / 官方通报" />
          </div>
        </div>
        <div>
          <label class="field-label">事实正文摘要 *</label>
          <textarea v-model="newArt.content" class="textarea" rows="3" placeholder="输入清晰客观的新闻正文与场景描述..."></textarea>
        </div>
        <div class="add-row-2">
          <div>
            <label class="field-label">核心实体（逗号分隔）</label>
            <input v-model="newArt.entitiesStr" class="input" placeholder="台风, 广州, 气象局" />
          </div>
          <div>
            <label class="field-label">视觉场景标签（逗号分隔）</label>
            <input v-model="newArt.sceneTagsStr" class="input" placeholder="暴雨街道, 城市高架" />
          </div>
        </div>
        <div class="form-actions">
          <span v-if="addMsg" class="form-msg">{{ addMsg }}</span>
          <button type="button" class="btn btn-primary" :disabled="adding" @click="submitArticle">
            {{ adding ? '正在入库并重建 FAISS 索引...' : '保存并重建 FAISS 索引' }}
          </button>
        </div>
      </div>
    </div>

    <div class="kb-main-grid">
      <!-- Left: FAISS Cosine Retrieval Sandbox -->
      <div class="panel">
        <div class="panel-header">
          <h3 class="panel-title">
            <Search :size="15" />
            <span>FAISS 向量召回调试台</span>
          </h3>
        </div>
        <div class="panel-body sandbox-body">
          <div>
            <label class="field-label">测试检索 Query（中/英文均可）</label>
            <div class="search-row">
              <input
                v-model="testQuery"
                class="input"
                placeholder="例如：圆形大会堂 多国代表 同声传译耳机"
                @keyup.enter="runSandboxSearch"
              />
              <button type="button" class="btn btn-primary" @click="runSandboxSearch">检索</button>
            </div>
          </div>

          <div class="thr-row">
            <span class="field-label" style="margin: 0">余弦相似度过滤阈值：<strong class="mono">{{ testThreshold.toFixed(2) }}</strong></span>
            <input
              type="range"
              min="0.06"
              max="0.60"
              step="0.02"
              :value="testThreshold"
              @input="onRangeInput"
              @change="runSandboxSearch"
            />
          </div>

          <div v-if="searchResults.length" class="sandbox-results">
            <div v-for="c in searchResults" :key="c.evidence_id" class="sb-card" :class="{ passed: c.passed_threshold }">
              <div class="sb-head">
                <span class="badge mono" :class="c.passed_threshold ? 'badge-ok' : 'badge-neutral'">
                  [{{ c.evidence_id }}] {{ c.passed_threshold ? '通过阈值' : '已过滤噪声' }}
                </span>
                <span class="mono sb-score">{{ c.similarity_score.toFixed(4) }}</span>
              </div>
              <div class="sb-title">{{ c.title }}</div>
              <div class="sb-bar-track">
                <div class="sb-bar-fill" :class="{ passed: c.passed_threshold }" :style="{ width: `${Math.min(100, c.similarity_score * 160)}%` }"></div>
              </div>
              <div class="sb-meta">{{ c.publish_date }} · {{ c.location }} · {{ c.source_outlet }}</div>
            </div>
          </div>
          <div v-else class="sb-empty">输入任意查询词测试 FAISS Top-5 召回与余弦相似度过滤效果。</div>
        </div>
      </div>

      <!-- Right: Knowledge Articles Directory -->
      <div class="panel">
        <div class="panel-header">
          <h3 class="panel-title">
            <BookOpen :size="15" />
            <span>本地知识库条目（展示 {{ articles.length }} / 共 {{ stats?.kb_total_articles || articles.length }} 条）</span>
          </h3>
          <input
            v-model="filterKw"
            class="input kb-filter"
            placeholder="按标题 / 地点 / 编号筛选..."
            @input="loadArticles"
          />
        </div>
        <div class="panel-body kb-list">
          <article v-for="art in articles" :key="art.id" class="kb-item">
            <div class="kb-item-head">
              <div class="kb-id-wrap">
                <span class="badge badge-accent mono">{{ art.id }}</span>
                <span class="badge badge-neutral mono">{{ art.data_split }}</span>
                <span class="kb-date">{{ art.publish_date }} · {{ art.location }}</span>
              </div>
              <button type="button" class="btn btn-sm btn-danger-ghost" @click="removeArticle(art.id)">
                <Trash2 :size="13" />
              </button>
            </div>
            <h4 class="kb-item-title">{{ art.title }}</h4>
            <p class="kb-item-content">{{ art.content }}</p>
            <div class="kb-tags">
              <span v-for="e in (art.entities || []).slice(0, 5)" :key="e" class="tag-chip">{{ e }}</span>
              <span class="kb-outlet">{{ art.source_outlet }}</span>
            </div>
          </article>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'
import { BookOpen, Plus, Search, ShieldCheck, Trash2 } from 'lucide-vue-next'
import { api } from '../api/client'

const stats = ref(null)
const articles = ref([])
const filterKw = ref('')

const testQuery = ref('George W Bush Texas Rangers baseball Arlington')
const testThreshold = ref(0.24)
const searchResults = ref([])

const showAddForm = ref(false)
const adding = ref(false)
const addMsg = ref('')
const newArt = reactive({
  title: '',
  content: '',
  publish_date: '2026-01-15',
  location: '',
  source_outlet: '官方新闻归档',
  entitiesStr: '',
  sceneTagsStr: '',
})

function onRangeInput(e) {
  testThreshold.value = Math.round(Number(e.target.value) * 100) / 100
}

async function loadAll() {
  const [st, list] = await Promise.all([api.getKnowledgeStats(), api.getKnowledge(filterKw.value)])
  stats.value = st
  articles.value = list
  if (st?.similarity_threshold != null) {
    testThreshold.value = Math.round(Number(st.similarity_threshold) * 100) / 100
  }
}

async function loadArticles() {
  articles.value = await api.getKnowledge(filterKw.value)
}

async function runSandboxSearch() {
  if (!testQuery.value.trim()) return
  const res = await api.searchKnowledge({
    query: testQuery.value.trim(),
    top_k: 5,
    threshold: Math.round(Number(testThreshold.value) * 100) / 100,
  })
  searchResults.value = res.candidates || []
}

async function submitArticle() {
  if (!newArt.title.trim() || !newArt.content.trim()) {
    addMsg.value = '请填写标题和事实正文'
    return
  }
  adding.value = true
  addMsg.value = ''
  try {
    await api.addKnowledge({
      title: newArt.title.trim(),
      content: newArt.content.trim(),
      publish_date: newArt.publish_date.trim(),
      location: newArt.location.trim(),
      source_outlet: newArt.source_outlet.trim(),
      entities: newArt.entitiesStr.split(/[,，]/).map((s) => s.trim()).filter(Boolean),
      scene_tags: newArt.sceneTagsStr.split(/[,，]/).map((s) => s.trim()).filter(Boolean),
      data_split: 'train',
    })
    newArt.title = ''
    newArt.content = ''
    newArt.location = ''
    newArt.entitiesStr = ''
    newArt.sceneTagsStr = ''
    showAddForm.value = false
    await loadAll()
  } catch (e) {
    addMsg.value = e.message
  } finally {
    adding.value = false
  }
}

async function removeArticle(id) {
  await api.deleteKnowledge(id)
  await loadAll()
}

onMounted(async () => {
  await loadAll()
  await runSandboxSearch()
})
</script>

<style scoped>
.kb-layout {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.audit-banner {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 12px;
  padding: 14px 16px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}

.audit-banner.ok {
  background: var(--ok-soft);
  border-color: var(--ok-border);
}

.audit-left {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  color: var(--ok);
}

.audit-left strong {
  color: var(--text-primary);
}

.audit-sub {
  font-size: 12px;
  color: var(--text-secondary);
  margin-top: 2px;
}

.kb-main-grid {
  display: grid;
  grid-template-columns: 400px 1fr;
  gap: 16px;
  align-items: start;
}

@media (max-width: 1024px) {
  .kb-main-grid {
    grid-template-columns: 1fr;
  }
}

.sandbox-body {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.search-row {
  display: flex;
  gap: 8px;
}

.thr-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: var(--bg-subtle);
  padding: 8px 10px;
  border-radius: 8px;
}

.sandbox-results {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.sb-card {
  border: 1px solid var(--border-subtle);
  border-radius: 9px;
  padding: 10px;
  background: #fafafa;
}

.sb-card.passed {
  background: #ffffff;
  border-color: var(--ok-border);
}

.sb-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 5px;
}

.sb-score {
  font-size: 12px;
  font-weight: 700;
  color: var(--text-primary);
}

.sb-title {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.sb-bar-track {
  height: 5px;
  background: var(--bg-subtle);
  border-radius: 999px;
  margin: 7px 0;
  overflow: hidden;
}

.sb-bar-fill {
  height: 100%;
  background: #94a3b8;
  border-radius: 999px;
}

.sb-bar-fill.passed {
  background: var(--ok);
}

.sb-meta {
  font-size: 11px;
  color: var(--text-muted);
}

.sb-empty {
  font-size: 12.5px;
  color: var(--text-muted);
  text-align: center;
  padding: 20px 0;
}

.kb-filter {
  max-width: 240px;
  padding: 6px 10px;
}

.kb-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  max-height: 680px;
}

.kb-item {
  border: 1px solid var(--border-subtle);
  border-radius: 10px;
  padding: 12px;
  background: #fcfcfd;
}

.kb-item-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.kb-id-wrap {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.kb-date {
  font-size: 11.5px;
  color: var(--text-muted);
}

.kb-item-title {
  margin: 6px 0 4px;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text-primary);
}

.kb-item-content {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.55;
}

.kb-tags {
  margin-top: 8px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
}

.tag-chip {
  font-size: 11px;
  padding: 1px 7px;
  border-radius: 5px;
  background: var(--bg-subtle);
  color: var(--text-secondary);
}

.kb-outlet {
  margin-left: auto;
  font-size: 11px;
  color: var(--text-muted);
}

.add-grid {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.add-row-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}

.form-actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 12px;
}

.form-msg {
  font-size: 12px;
  color: var(--danger);
}
</style>
