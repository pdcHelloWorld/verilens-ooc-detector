<template>
  <div
    class="panel workflow-panel"
    @dragover.prevent="onCanvasDragOver"
    @drop.prevent="onCanvasDrop"
  >
    <!-- Header -->
    <div class="panel-header wf-header">
      <div class="wf-title-wrap">
        <h2 class="panel-title">
          <GitBranch :size="16" />
          <span>多智能体协同工作流</span>
        </h2>
        <span class="wf-drag-guide">支持拖入图片 / 配文至对应节点</span>
      </div>
      <div class="wf-header-meta">
        <span v-if="feedbackBanner" class="badge badge-warn">
          <RefreshCw :size="11" />
          双通道补检已触发
        </span>
        <span class="badge" :class="isRunning ? 'badge-accent' : hasResult ? 'badge-ok' : 'badge-neutral'">
          {{ isRunning ? '流水线执行中...' : hasResult ? `总耗时 ${totalLatencyMs} ms` : '就绪待检' }}
        </span>
      </div>
    </div>

    <!-- Interactive Run & Pairing Action Dock -->
    <div class="wf-action-dock">
      <div class="pair-status-row">
        <div class="pair-status-pill" :class="pairStatus.kind">
          <component :is="pairStatusIcon" :size="13" />
          <span>{{ pairStatus.label }}</span>
        </div>
        <button
          v-if="pairStatus.kind === 'mixed'"
          type="button"
          class="btn btn-xs"
          :disabled="isRunning"
          @click="$emit('restore-pair')"
        >
          恢复原配对
        </button>
      </div>

      <div class="dock-controls">
        <label class="feedback-chip" :class="{ active: enableFeedback }">
          <input
            type="checkbox"
            :checked="enableFeedback"
            :disabled="isRunning"
            @change="$emit('update:enableFeedback', $event.target.checked)"
          />
          <span>双通道补检</span>
        </label>

        <label
          class="feedback-chip"
          :class="{ active: enableWebSearch }"
          title="演示开关（默认关闭）：开启后同步调用公开 Wikipedia 接口补充实时联网证据；离线评测严格关闭以防同源泄漏"
        >
          <input
            id="toggle-web-search"
            type="checkbox"
            :checked="enableWebSearch"
            :disabled="isRunning"
            @change="$emit('update:enableWebSearch', $event.target.checked)"
          />
          <span>联网检索</span>
        </label>

        <button
          id="btn-start-detect"
          type="button"
          class="btn btn-primary btn-sm dock-btn-primary"
          :disabled="!apiReady || isRunning || !canSubmit"
          @click="$emit('start-detect')"
        >
          <Play v-if="!isRunning || compareLoading" :size="13" />
          <Loader2 v-else :size="13" class="spin" />
          <span>{{ isRunning && !compareLoading ? '核查中...' : '启动多智能体检测' }}</span>
        </button>

        <button
          id="btn-start-compare"
          type="button"
          class="btn btn-sm"
          :disabled="!apiReady || isRunning || !canSubmit"
          @click="$emit('start-compare')"
        >
          <GitCompare v-if="!compareLoading" :size="13" />
          <Loader2 v-else :size="13" class="spin" />
          <span>{{ compareLoading ? '对比中...' : '单模型同屏对照' }}</span>
        </button>
      </div>
    </div>

    <div v-if="!apiReady" class="api-missing-bar">
      <AlertCircle :size="15" />
      <span>请先在「模型配置」中填入 API Key，配置完成后即可启用多智能体检测与同屏对照。</span>
      <button type="button" class="btn btn-xs btn-primary" @click="$emit('open-settings')">
        去配置 API Key
      </button>
    </div>

    <!-- Pipeline Progress Stepper -->
    <div class="pipeline-stepper" aria-label="流水线进度">
      <div
        v-for="(step, idx) in pipelineSteps"
        :key="step.id"
        class="stepper-item"
        :class="step.status"
      >
        <span class="stepper-dot">{{ idx + 1 }}</span>
        <span class="stepper-text">{{ step.label }}</span>
        <span v-if="idx < pipelineSteps.length - 1" class="stepper-line"></span>
      </div>
    </div>

    <div v-if="errorMsg" class="wf-error-bar">{{ errorMsg }}</div>

    <!-- Main Interactive DAG Viewport -->
    <div class="workflow-viewport">
      <div class="dag-stage">
        <!-- Row 1: Node 1 (Visual Agent - Drop Image) & Node 2 (Text Agent - Drop Text) -->
        <div class="dag-row-two">
          <!-- Node 1: Visual Agent -->
          <div
            id="drop-zone-visual-agent"
            role="button"
            tabindex="0"
            class="agent-node agent-node-input"
            :class="[
              statusClass(nodes.visual_agent.status),
              {
                selected: selectedNode === 'visual_agent',
                'drop-eligible': isVisualEligible,
                'drop-hover': overVisual && !visualWrongType,
                'drop-wrong': overVisual && visualWrongType,
                'animate-drop-pop': visualDropFlash,
                'animate-soft-shake': visualShake,
              },
            ]"
            @click="selectedNode = 'visual_agent'"
            @keydown.enter.self="selectedNode = 'visual_agent'"
            @dragenter.prevent.stop="onVisualDragEnter"
            @dragover.prevent.stop="onVisualDragOver"
            @dragleave.prevent.stop="onVisualDragLeave"
            @drop.prevent.stop="onVisualDrop"
          >
            <!-- Drop Overlay -->
            <transition name="overlay-fade">
              <div v-if="overVisual" class="drop-overlay" :class="visualWrongType ? 'wrong' : 'visual'">
                <component :is="visualWrongType ? AlertCircle : ImagePlus" :size="18" />
                <span>
                  {{
                    visualWrongType
                      ? '文本配文请拖入右侧「2. 文本抽取 Agent」'
                      : dragState.kind === 'pair'
                        ? '松开鼠标 · 载入整组图文样例'
                        : '松开鼠标 · 注入「视觉理解 Agent」'
                  }}
                </span>
              </div>
            </transition>

            <div class="node-top">
              <div class="node-icon node-icon-visual"><Eye :size="15" /></div>
              <div class="node-meta">
                <div class="node-name">1. 视觉理解 Agent</div>
                <div class="node-sub">盲视解析 · 定向像素复核</div>
              </div>
              <span class="node-status-dot" :class="nodes.visual_agent.status"></span>
            </div>

            <!-- Interactive Image Input Slot -->
            <div class="agent-slot" :class="{ filled: !!visualInput.previewUrl, eligible: isVisualEligible }">
              <input
                ref="nodeFileInput"
                type="file"
                accept="image/*"
                hidden
                @change="onLocalFileChange"
              />
              <template v-if="visualInput.previewUrl">
                <div class="slot-img-wrap">
                  <img :src="visualInput.previewUrl" alt="已载入图像" class="slot-thumb" />
                  <div class="slot-img-info">
                    <div class="slot-tag-row">
                      <span class="slot-chip visual-chip mono">{{ visualInput.sourceId || 'LOCAL' }}</span>
                      <span v-if="visualInput.sourceOutlet" class="slot-outlet">{{ visualInput.sourceOutlet }}</span>
                    </div>
                    <div class="slot-img-hint">拖入新图可随时热替换</div>
                  </div>
                  <div class="slot-actions" @click.stop>
                    <button
                      type="button"
                      class="slot-icon-btn"
                      title="上传本地图片替换"
                      :disabled="isRunning"
                      @click="nodeFileInput?.click()"
                    >
                      <Upload :size="12" />
                    </button>
                    <button
                      type="button"
                      class="slot-icon-btn danger"
                      title="移除图片"
                      :disabled="isRunning"
                      @click="$emit('clear-image')"
                    >
                      <X :size="12" />
                    </button>
                  </div>
                </div>
              </template>
              <div
                v-else
                class="slot-empty"
                @click.stop="!isRunning && nodeFileInput?.click()"
              >
                <ImagePlus :size="15" />
                <span>拖入左侧图片或点击上传</span>
              </div>
            </div>

            <div class="node-desc">{{ nodes.visual_agent.summary }}</div>
            <div class="node-foot">
              <span>{{ statusLabel(nodes.visual_agent.status) }}</span>
              <span v-if="nodes.visual_agent.latencyMs" class="mono">{{ nodes.visual_agent.latencyMs }}ms</span>
            </div>
          </div>

          <!-- Connector 1 -> 2 with animated packet -->
          <div class="h-connector">
            <svg width="38" height="28" viewBox="0 0 38 28">
              <path
                id="edge-1-2"
                d="M 2 14 L 29 14"
                fill="none"
                :stroke="edgeColor(nodes.visual_agent.status, nodes.text_agent.status)"
                stroke-width="2"
                stroke-linecap="round"
                :class="{ 'animate-dash': nodes.text_agent.status === 'running' }"
              />
              <polygon
                points="27,9 36,14 27,19"
                :fill="edgeColor(nodes.visual_agent.status, nodes.text_agent.status)"
              />
              <circle
                v-if="nodes.text_agent.status === 'running'"
                r="3.2"
                fill="#2563eb"
              >
                <animateMotion dur="0.9s" repeatCount="indefinite" path="M 2 14 L 29 14" />
              </circle>
            </svg>
          </div>

          <!-- Node 2: Text Agent -->
          <div
            id="drop-zone-text-agent"
            role="button"
            tabindex="0"
            class="agent-node agent-node-input"
            :class="[
              statusClass(nodes.text_agent.status),
              {
                selected: selectedNode === 'text_agent',
                'drop-eligible-text': isTextEligible,
                'drop-hover-text': overText && !textWrongType,
                'drop-wrong': overText && textWrongType,
                'animate-drop-pop': textDropFlash,
                'animate-soft-shake': textShake,
              },
            ]"
            @click="selectedNode = 'text_agent'"
            @keydown.enter.self="selectedNode = 'text_agent'"
            @dragenter.prevent.stop="onTextDragEnter"
            @dragover.prevent.stop="onTextDragOver"
            @dragleave.prevent.stop="onTextDragLeave"
            @drop.prevent.stop="onTextDrop"
          >
            <!-- Drop Overlay -->
            <transition name="overlay-fade">
              <div v-if="overText" class="drop-overlay" :class="textWrongType ? 'wrong' : 'text'">
                <component :is="textWrongType ? AlertCircle : FileText" :size="18" />
                <span>
                  {{
                    textWrongType
                      ? '新闻图片请拖入左侧「1. 视觉理解 Agent」'
                      : dragState.kind === 'pair'
                        ? '松开鼠标 · 载入整组图文样例'
                        : '松开鼠标 · 注入「文本抽取 Agent」'
                  }}
                </span>
              </div>
            </transition>

            <div class="node-top">
              <div class="node-icon node-icon-text"><FileText :size="15" /></div>
              <div class="node-meta">
                <div class="node-name">2. 文本抽取 Agent</div>
                <div class="node-sub">时空主体拆解 · 检索 Query</div>
              </div>
              <span class="node-status-dot" :class="nodes.text_agent.status"></span>
            </div>

            <!-- Interactive Caption Input Slot -->
            <div class="agent-slot" :class="{ filled: !!textInput.caption, eligible: isTextEligible }">
              <template v-if="editingCaption">
                <div class="slot-inline-editor" @click.stop>
                  <textarea
                    v-model="draftCaption"
                    class="slot-textarea"
                    rows="2"
                    placeholder="输入自定义新闻配文..."
                    @keydown.esc="editingCaption = false"
                  ></textarea>
                  <div class="slot-editor-bar">
                    <button type="button" class="btn btn-xs" @click="editingCaption = false">取消</button>
                    <button type="button" class="btn btn-xs btn-primary" @click="commitInlineCaption">应用</button>
                  </div>
                </div>
              </template>
              <template v-else-if="textInput.caption">
                <div class="slot-text-wrap">
                  <div class="slot-text-head">
                    <div class="slot-tag-row">
                      <span class="slot-chip text-chip mono">{{ textInput.sourceId || 'CUSTOM' }}</span>
                      <span v-if="textInput.sourceOutlet" class="slot-outlet">{{ textInput.sourceOutlet }}</span>
                    </div>
                    <div class="slot-actions" @click.stop>
                      <button
                        type="button"
                        class="slot-icon-btn"
                        title="编辑配文"
                        :disabled="isRunning"
                        @click="openInlineEditor"
                      >
                        <Pencil :size="11" />
                      </button>
                      <button
                        type="button"
                        class="slot-icon-btn danger"
                        title="清空配文"
                        :disabled="isRunning"
                        @click="$emit('clear-text')"
                      >
                        <X :size="12" />
                      </button>
                    </div>
                  </div>
                  <div class="slot-caption-preview" :title="textInput.caption">{{ textInput.caption }}</div>
                </div>
              </template>
              <div
                v-else
                class="slot-empty"
                @click.stop="!isRunning && openInlineEditor()"
              >
                <FileText :size="15" />
                <span>拖入左侧文本或点击输入配文</span>
              </div>
            </div>

            <div class="node-desc">{{ nodes.text_agent.summary }}</div>
            <div class="node-foot">
              <span>{{ statusLabel(nodes.text_agent.status) }}</span>
              <span v-if="nodes.text_agent.latencyMs" class="mono">{{ nodes.text_agent.latencyMs }}ms</span>
            </div>
          </div>
        </div>

        <!-- Down Connector Row 1 -> Node 3 -->
        <div class="v-connector">
          <svg width="280" height="32" viewBox="0 0 280 32">
            <path
              d="M 74 0 C 74 16, 140 12, 140 24"
              fill="none"
              :stroke="edgeColor(nodes.visual_agent.status, nodes.retrieval_agent.status)"
              stroke-width="1.8"
              stroke-dasharray="4 4"
              opacity="0.7"
            />
            <path
              d="M 206 0 C 206 16, 140 10, 140 24"
              fill="none"
              :stroke="edgeColor(nodes.text_agent.status, nodes.retrieval_agent.status)"
              stroke-width="2"
              :class="{ 'animate-dash': nodes.retrieval_agent.status === 'running' }"
            />
            <polygon
              points="135,22 140,31 145,22"
              :fill="edgeColor(nodes.text_agent.status, nodes.retrieval_agent.status)"
            />
            <circle v-if="nodes.retrieval_agent.status === 'running'" r="3.2" fill="#2563eb">
              <animateMotion dur="0.9s" repeatCount="indefinite" path="M 206 0 C 206 16, 140 10, 140 24" />
            </circle>
          </svg>
        </div>

        <!-- Row 2 & 3 with Dual-Channel Feedback Loop Rail -->
        <div class="feedback-wrapper">
          <div class="center-stack">
            <!-- Node 3: Retrieval Agent -->
            <div
              role="button"
              tabindex="0"
              class="agent-node agent-node-wide"
              :class="[statusClass(nodes.retrieval_agent.status), { selected: selectedNode === 'retrieval_agent' }]"
              @click="selectedNode = 'retrieval_agent'"
              @keydown.enter.self="selectedNode = 'retrieval_agent'"
            >
              <div class="node-top">
                <div class="node-icon node-icon-rag"><Database :size="15" /></div>
                <div class="node-meta">
                  <div class="node-name">
                    3. 证据检索 Agent（FAISS RAG）
                    <span v-if="nodes.retrieval_agent.round > 1" class="badge badge-warn" style="margin-left: 6px">
                      第 2 轮视觉补检
                    </span>
                  </div>
                  <div class="node-sub">3,500 条防泄漏 VisualNews 向量库 · 余弦 Top-5 召回</div>
                </div>
                <span class="node-status-dot" :class="nodes.retrieval_agent.status"></span>
              </div>
              <div class="node-desc">{{ nodes.retrieval_agent.summary }}</div>
              <div class="node-foot">
                <span>{{ statusLabel(nodes.retrieval_agent.status) }}</span>
                <span v-if="nodes.retrieval_agent.latencyMs" class="mono">{{ nodes.retrieval_agent.latencyMs }}ms</span>
              </div>
            </div>

            <!-- Down Connector 3 -> 4 -->
            <div class="v-connector-sm">
              <svg width="44" height="28" viewBox="0 0 44 28">
                <line
                  x1="22"
                  y1="0"
                  x2="22"
                  y2="20"
                  :stroke="edgeColor(nodes.retrieval_agent.status, nodes.arbitration_agent.status)"
                  stroke-width="2"
                  :class="{ 'animate-dash': nodes.arbitration_agent.status === 'running' }"
                />
                <polygon
                  points="17,18 22,27 27,18"
                  :fill="edgeColor(nodes.retrieval_agent.status, nodes.arbitration_agent.status)"
                />
                <circle v-if="nodes.arbitration_agent.status === 'running'" r="3.2" fill="#2563eb">
                  <animateMotion dur="0.75s" repeatCount="indefinite" path="M 22 0 L 22 20" />
                </circle>
              </svg>
            </div>

            <!-- Node 4: Arbitration Agent -->
            <div
              role="button"
              tabindex="0"
              class="agent-node agent-node-wide"
              :class="[statusClass(nodes.arbitration_agent.status), { selected: selectedNode === 'arbitration_agent' }]"
              @click="selectedNode = 'arbitration_agent'"
              @keydown.enter.self="selectedNode = 'arbitration_agent'"
            >
              <div class="node-top">
                <div class="node-icon node-icon-arb"><Scale :size="15" /></div>
                <div class="node-meta">
                  <div class="node-name">4. 仲裁 Agent（反确认偏误三维度核验）</div>
                  <div class="node-sub">主体 / 时空 / 事件逻辑 · 双向证据隔离 · 证据编号绑定</div>
                </div>
                <span class="node-status-dot" :class="nodes.arbitration_agent.status"></span>
              </div>
              <div class="node-desc">{{ nodes.arbitration_agent.summary }}</div>
              <div class="node-foot">
                <span>{{ statusLabel(nodes.arbitration_agent.status) }}</span>
                <span v-if="nodes.arbitration_agent.latencyMs" class="mono">{{ nodes.arbitration_agent.latencyMs }}ms</span>
              </div>
            </div>
          </div>

          <!-- Right-side Conditional Feedback Loop SVG -->
          <div class="feedback-rail" :class="{ active: feedbackTriggered }">
            <svg width="74" height="176" viewBox="0 0 74 176">
              <path
                d="M 4 146 C 58 146, 58 28, 12 28"
                fill="none"
                :stroke="feedbackTriggered ? '#d97706' : '#cbd5e1'"
                :stroke-width="feedbackTriggered ? 2.4 : 1.5"
                :stroke-dasharray="feedbackTriggered ? '6 5' : '4 4'"
                :class="{ 'animate-dash': feedbackTriggered && isRunning }"
              />
              <polygon
                points="14,23 4,28 14,33"
                :fill="feedbackTriggered ? '#d97706' : '#cbd5e1'"
              />
              <circle v-if="feedbackTriggered && isRunning" r="3.4" fill="#d97706">
                <animateMotion dur="1.3s" repeatCount="indefinite" path="M 4 146 C 58 146, 58 28, 12 28" />
              </circle>
            </svg>
            <div class="feedback-label" :class="{ active: feedbackTriggered }">
              <RefreshCw :size="10" :class="{ spin: feedbackTriggered && isRunning }" />
              <span>{{ feedbackTriggered ? '双通道补检' : '补检闭环' }}</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Feedback Event Notice -->
      <transition name="view-fade">
        <div v-if="feedbackBanner" class="feedback-callout">
          <RefreshCw :size="14" />
          <div>
            <strong>双通道单轮反馈闭环已执行：</strong>
            <span>{{ feedbackBanner }}</span>
          </div>
        </div>
      </transition>

      <!-- Click-to-Inspect Node Output Drawer -->
      <div class="inspector-card">
        <div class="inspector-header">
          <div class="inspector-title">
            <Code2 :size="14" />
            <span>节点中间输出检查器 · {{ nodeTitleMap[selectedNode] }}</span>
          </div>
          <button
            v-if="selectedOutput"
            type="button"
            class="btn btn-xs"
            @click="showRawJson = !showRawJson"
          >
            {{ showRawJson ? '结构化视图' : '查看原始 JSON' }}
          </button>
        </div>

        <transition name="view-fade" mode="out-in">
          <div v-if="!selectedOutput" key="empty" class="inspector-empty">
            向节点 1 拖入图片、向节点 2 拖入文本后点击「启动多智能体检测」，可点击任意 Agent 节点查看 JSON 中间态与余弦相似度得分。
          </div>

          <pre v-else-if="showRawJson" :key="`${selectedNode}-json`" class="json-pre mono">{{
            JSON.stringify(selectedOutput, null, 2)
          }}</pre>

          <div v-else :key="`${selectedNode}-struct`" class="inspector-body">
            <!-- Visual Inspector -->
            <template v-if="selectedNode === 'visual_agent'">
              <div class="kv-row">
                <span class="kv-k">画面摘要</span>
                <span class="kv-v">{{ selectedOutput.summary }}</span>
              </div>
              <div class="kv-row">
                <span class="kv-k">识别实体</span>
                <div class="chip-list">
                  <span v-for="e in selectedOutput.entities || []" :key="e" class="chip">{{ e }}</span>
                </div>
              </div>
              <div class="kv-row">
                <span class="kv-k">场景 / 地标</span>
                <span class="kv-v">{{ selectedOutput.scene }} · {{ selectedOutput.location_cues }}</span>
              </div>
              <div class="kv-row">
                <span class="kv-k">光照与天气</span>
                <span class="kv-v">{{ selectedOutput.time_weather_cues }}</span>
              </div>
              <div v-if="selectedOutput.ocr_text?.length" class="kv-row">
                <span class="kv-k">画面 OCR</span>
                <div class="chip-list">
                  <span v-for="t in selectedOutput.ocr_text" :key="t" class="chip mono">{{ t }}</span>
                </div>
              </div>
              <div v-if="selectedOutput.targeted_visual_check" class="targeted-recheck-box">
                <div class="targeted-head">
                  <span class="badge badge-warn">V4 定向像素复核</span>
                  <span
                    class="badge"
                    :class="
                      selectedOutput.targeted_visual_check.visual_verdict === 'HARD_CONFLICT'
                        ? 'badge-danger'
                        : 'badge-ok'
                    "
                  >
                    {{ selectedOutput.targeted_visual_check.visual_verdict }}
                    ({{ Math.round((selectedOutput.targeted_visual_check.confidence || 0) * 100) }}%)
                  </span>
                </div>
                <p class="targeted-summary">
                  {{ selectedOutput.targeted_visual_check.contradiction_summary || '未发现显著像素硬冲突。' }}
                </p>
              </div>
            </template>

            <!-- Text Inspector -->
            <template v-else-if="selectedNode === 'text_agent'">
              <div class="kv-row">
                <span class="kv-k">声称时空</span>
                <span class="kv-v">
                  时间：<strong>{{ selectedOutput.claimed_time }}</strong> ｜ 地点：<strong>{{ selectedOutput.claimed_location }}</strong>
                </span>
              </div>
              <div class="kv-row">
                <span class="kv-k">抽取主体</span>
                <div class="chip-list">
                  <span v-for="e in selectedOutput.subject_entities || []" :key="e" class="chip">{{ e }}</span>
                </div>
              </div>
              <div class="kv-row">
                <span class="kv-k">首轮检索 Query</span>
                <div class="query-list">
                  <div v-for="(q, idx) in selectedOutput.retrieval_queries || []" :key="idx" class="query-item mono">
                    Q{{ idx + 1 }}: {{ q }}
                  </div>
                </div>
              </div>
            </template>

            <!-- Retrieval Inspector -->
            <template v-else-if="selectedNode === 'retrieval_agent'">
              <div v-for="rd in selectedOutput.rounds || []" :key="rd.round" class="round-block">
                <div class="round-head">
                  <span class="badge" :class="rd.round > 1 ? 'badge-warn' : 'badge-accent'">
                    第 {{ rd.round }} 轮{{ rd.round > 1 ? '（视觉改写补检）' : '（首轮配文检索）' }}
                  </span>
                  <span class="round-meta mono">
                    阈值 {{ rd.threshold.toFixed(2) }} · VisualNews 知识库
                    {{ rd.kb_valid_count ?? rd.valid_evidences.filter((e) => e.source_type !== 'live_web').length }} 条<template
                      v-if="(rd.web_valid_count ?? rd.valid_evidences.filter((e) => e.source_type === 'live_web').length) > 0"
                    >
                      · 实时联网 Wikipedia
                      {{ rd.web_valid_count ?? rd.valid_evidences.filter((e) => e.source_type === 'live_web').length }} 条</template
                    >
                  </span>
                </div>
                <div class="query-list" style="margin-bottom: 8px">
                  <div v-for="(q, idx) in rd.queries" :key="idx" class="query-item mono">
                    Query {{ idx + 1 }}: {{ q }}
                  </div>
                </div>
                <div class="cand-list">
                  <div v-for="c in rd.top_k_candidates" :key="`${rd.round}-${c.evidence_id}`" class="cand-row">
                    <span class="badge mono" :class="c.passed_threshold ? 'badge-ok' : 'badge-neutral'">
                      [{{ c.evidence_id }}]
                    </span>
                    <span v-if="c.source_type === 'live_web'" class="badge badge-warn">联网</span>
                    <span class="cand-title">{{ c.title }}</span>
                    <span class="cand-score mono" :class="{ pass: c.passed_threshold }">
                      {{ c.similarity_score.toFixed(3) }}
                    </span>
                  </div>
                </div>
              </div>
            </template>

            <!-- Arbitration Inspector -->
            <template v-else-if="selectedNode === 'arbitration_agent'">
              <div class="kv-row">
                <span class="kv-k">最终裁定</span>
                <span class="kv-v">
                  <strong>{{ selectedOutput.display_label_zh }}</strong>
                  （二分类主标签: <span class="mono">{{ selectedOutput.binary_label }}</span>，置信度
                  {{ Math.round((selectedOutput.confidence || 0) * 100) }}%）
                </span>
              </div>
              <div v-if="selectedOutput.rewritten_queries?.length" class="kv-row">
                <span class="kv-k">改写补检 Query</span>
                <div class="query-list">
                  <div v-for="(q, idx) in selectedOutput.rewritten_queries" :key="idx" class="query-item mono">
                    R2-Q{{ idx + 1 }}: {{ q }}
                  </div>
                </div>
              </div>
              <div class="kv-row">
                <span class="kv-k">绑定证据编号</span>
                <div class="chip-list">
                  <span v-if="!selectedOutput.cited_evidence_ids?.length" class="badge badge-warn">无外部证据（保守模式）</span>
                  <span v-for="cid in selectedOutput.cited_evidence_ids || []" :key="cid" class="badge badge-accent mono">
                    [{{ cid }}]
                  </span>
                </div>
              </div>
            </template>
          </div>
        </transition>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import {
  AlertCircle,
  CheckCircle2,
  Code2,
  Database,
  Eye,
  FileText,
  GitBranch,
  GitCompare,
  ImagePlus,
  Layers,
  Loader2,
  Pencil,
  Play,
  RefreshCw,
  Scale,
  Shuffle,
  Upload,
  X,
} from 'lucide-vue-next'

const props = defineProps({
  nodes: { type: Object, required: true },
  apiReady: { type: Boolean, default: false },
  isRunning: { type: Boolean, default: false },
  compareLoading: { type: Boolean, default: false },
  canSubmit: { type: Boolean, default: false },
  enableFeedback: { type: Boolean, default: true },
  enableWebSearch: { type: Boolean, default: false },
  hasResult: { type: Boolean, default: false },
  totalLatencyMs: { type: Number, default: 0 },
  feedbackTriggered: { type: Boolean, default: false },
  feedbackBanner: { type: String, default: '' },
  errorMsg: { type: String, default: '' },
  visualInput: {
    type: Object,
    default: () => ({ previewUrl: '', sourceId: '', sourceOutlet: '' }),
  },
  textInput: {
    type: Object,
    default: () => ({ caption: '', sourceId: '', sourceOutlet: '' }),
  },
  pairStatus: {
    type: Object,
    default: () => ({ kind: 'empty', label: '请拖入图片与配文' }),
  },
  dragState: {
    type: Object,
    default: () => ({ active: false, kind: null, sourceId: null }),
  },
})

const emit = defineEmits([
  'drop-image-asset',
  'drop-text-asset',
  'drop-pair-asset',
  'drop-local-file',
  'clear-image',
  'clear-text',
  'update-caption',
  'restore-pair',
  'start-detect',
  'start-compare',
  'open-settings',
  'update:enableFeedback',
  'update:enableWebSearch',
])

const selectedNode = ref('visual_agent')
const showRawJson = ref(false)
const nodeFileInput = ref(null)

// Drag hover & feedback states
const overVisual = ref(false)
const overText = ref(false)
const visualDropFlash = ref(false)
const textDropFlash = ref(false)
const visualShake = ref(false)
const textShake = ref(false)

// Inline caption editor inside Text Agent
const editingCaption = ref(false)
const draftCaption = ref('')

const nodeTitleMap = {
  visual_agent: '视觉理解 Agent',
  text_agent: '文本抽取 Agent',
  retrieval_agent: '证据检索 Agent (RAG)',
  arbitration_agent: '仲裁 Agent',
}

const isVisualEligible = computed(
  () => props.dragState?.active && (props.dragState.kind === 'image' || props.dragState.kind === 'pair')
)
const isTextEligible = computed(
  () => props.dragState?.active && (props.dragState.kind === 'text' || props.dragState.kind === 'pair')
)
const visualWrongType = computed(() => props.dragState?.active && props.dragState.kind === 'text')
const textWrongType = computed(() => props.dragState?.active && props.dragState.kind === 'image')

const pairStatusIcon = computed(() => {
  if (props.pairStatus.kind === 'matched') return CheckCircle2
  if (props.pairStatus.kind === 'mixed') return Shuffle
  if (props.pairStatus.kind === 'custom') return Layers
  return AlertCircle
})

const pipelineSteps = computed(() => [
  { id: 'visual_agent', label: '视觉解析', status: props.nodes.visual_agent.status },
  { id: 'text_agent', label: '文本抽取', status: props.nodes.text_agent.status },
  { id: 'retrieval_agent', label: 'FAISS 检索', status: props.nodes.retrieval_agent.status },
  { id: 'arbitration_agent', label: '交叉仲裁', status: props.nodes.arbitration_agent.status },
])

function triggerVisualFlash() {
  visualDropFlash.value = false
  requestAnimationFrame(() => {
    visualDropFlash.value = true
    setTimeout(() => (visualDropFlash.value = false), 460)
  })
}

function triggerTextFlash() {
  textDropFlash.value = false
  requestAnimationFrame(() => {
    textDropFlash.value = true
    setTimeout(() => (textDropFlash.value = false), 460)
  })
}

function triggerVisualShake() {
  visualShake.value = true
  setTimeout(() => (visualShake.value = false), 320)
}

function triggerTextShake() {
  textShake.value = true
  setTimeout(() => (textShake.value = false), 320)
}

function parseDragPayload(e) {
  try {
    const raw = e.dataTransfer?.getData('application/x-verilens')
    if (raw) return JSON.parse(raw)
  } catch {
    // ignore
  }
  return null
}

function onVisualDragEnter(e) {
  overVisual.value = true
  if (e.dataTransfer) e.dataTransfer.dropEffect = visualWrongType.value ? 'none' : 'copy'
}

function onVisualDragOver(e) {
  overVisual.value = true
  if (e.dataTransfer) e.dataTransfer.dropEffect = visualWrongType.value ? 'none' : 'copy'
}

function onVisualDragLeave(e) {
  if (!e.currentTarget.contains(e.relatedTarget)) {
    overVisual.value = false
  }
}

function onVisualDrop(e) {
  overVisual.value = false
  if (props.isRunning) return

  // 1. Local image file dropped from OS
  const file = e.dataTransfer?.files?.[0]
  if (file && file.type.startsWith('image/')) {
    emit('drop-local-file', file)
    triggerVisualFlash()
    selectedNode.value = 'visual_agent'
    return
  }

  // 2. Preset asset payload
  const payload = parseDragPayload(e)
  if (!payload) return
  if (payload.kind === 'image' && payload.sample) {
    emit('drop-image-asset', payload.sample)
    triggerVisualFlash()
    selectedNode.value = 'visual_agent'
  } else if (payload.kind === 'pair' && payload.sample) {
    emit('drop-pair-asset', payload.sample)
    triggerVisualFlash()
    triggerTextFlash()
  } else if (payload.kind === 'text') {
    triggerVisualShake()
  }
}

function onTextDragEnter(e) {
  overText.value = true
  if (e.dataTransfer) e.dataTransfer.dropEffect = textWrongType.value ? 'none' : 'copy'
}

function onTextDragOver(e) {
  overText.value = true
  if (e.dataTransfer) e.dataTransfer.dropEffect = textWrongType.value ? 'none' : 'copy'
}

function onTextDragLeave(e) {
  if (!e.currentTarget.contains(e.relatedTarget)) {
    overText.value = false
  }
}

function onTextDrop(e) {
  overText.value = false
  if (props.isRunning) return

  const payload = parseDragPayload(e)
  if (payload) {
    if (payload.kind === 'text' && payload.sample) {
      emit('drop-text-asset', payload.sample)
      triggerTextFlash()
      selectedNode.value = 'text_agent'
    } else if (payload.kind === 'pair' && payload.sample) {
      emit('drop-pair-asset', payload.sample)
      triggerVisualFlash()
      triggerTextFlash()
    } else if (payload.kind === 'image') {
      triggerTextShake()
    }
    return
  }

  // Fallback: plain text dragged from elsewhere
  const plain = e.dataTransfer?.getData('text/plain')?.trim()
  if (plain) {
    emit('update-caption', plain)
    triggerTextFlash()
    selectedNode.value = 'text_agent'
  }
}

function onCanvasDragOver(e) {
  if (props.dragState?.kind === 'pair' && e.dataTransfer) {
    e.dataTransfer.dropEffect = 'copy'
  }
}

function onCanvasDrop(e) {
  if (props.isRunning) return
  const payload = parseDragPayload(e)
  if (payload?.kind === 'pair' && payload.sample) {
    emit('drop-pair-asset', payload.sample)
    triggerVisualFlash()
    triggerTextFlash()
  }
}

function onLocalFileChange(e) {
  const file = e.target.files?.[0]
  if (file) {
    emit('drop-local-file', file)
    triggerVisualFlash()
  }
  e.target.value = ''
}

function openInlineEditor() {
  draftCaption.value = props.textInput?.caption || ''
  editingCaption.value = true
}

function commitInlineCaption() {
  emit('update-caption', draftCaption.value)
  editingCaption.value = false
  triggerTextFlash()
}

// Reset drag hover overlays when drag ends globally
watch(
  () => props.dragState?.active,
  (active) => {
    if (!active) {
      overVisual.value = false
      overText.value = false
    }
  }
)

// Trigger subtle pop when input changes from sidebar quick-click too
watch(
  () => props.visualInput?.previewUrl,
  (nv, ov) => {
    if (nv && nv !== ov) triggerVisualFlash()
  }
)

watch(
  () => props.textInput?.caption,
  (nv, ov) => {
    if (nv && nv !== ov && !editingCaption.value) triggerTextFlash()
  }
)

// Auto-focus latest running/completed node while streaming
watch(
  () => [
    props.nodes.visual_agent.status,
    props.nodes.text_agent.status,
    props.nodes.retrieval_agent.status,
    props.nodes.arbitration_agent.status,
  ],
  () => {
    for (const id of ['arbitration_agent', 'retrieval_agent', 'text_agent', 'visual_agent']) {
      if (props.nodes[id].status === 'running') {
        selectedNode.value = id
        return
      }
    }
    if (props.nodes.arbitration_agent.output) {
      selectedNode.value = 'arbitration_agent'
    }
  }
)

const selectedOutput = computed(() => props.nodes[selectedNode.value]?.output || null)

function statusClass(status) {
  return {
    'node-running animate-pulse-node': status === 'running',
    'node-done': status === 'completed',
    'node-warn': status === 'warning',
  }
}

function statusLabel(status) {
  switch (status) {
    case 'running':
      return '执行中...'
    case 'completed':
      return '已完成'
    case 'warning':
      return '阈值未命中 / 保守态'
    default:
      return '等待执行'
  }
}

function edgeColor(fromStatus, toStatus) {
  if (toStatus === 'running') return '#2563eb'
  if (fromStatus === 'completed' || fromStatus === 'warning') return '#059669'
  return '#cbd5e1'
}
</script>

<style scoped>
.workflow-panel {
  overflow: hidden;
}

.wf-header {
  flex-wrap: wrap;
}

.wf-title-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.wf-drag-guide {
  font-size: 11px;
  color: var(--text-muted);
  background: var(--bg-subtle);
  padding: 2px 8px;
  border-radius: 6px;
}

.wf-header-meta {
  display: flex;
  align-items: center;
  gap: 7px;
}

/* Action Dock */
.wf-action-dock {
  padding: 11px 16px;
  background: linear-gradient(180deg, #fbfcfe 0%, #f7f9fc 100%);
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.pair-status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.pair-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 8px;
  background: var(--bg-subtle);
  color: var(--text-secondary);
  border: 1px solid var(--border-subtle);
}

.pair-status-pill.matched {
  background: var(--ok-soft);
  color: var(--ok);
  border-color: var(--ok-border);
}

.pair-status-pill.mixed {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent-border);
}

.pair-status-pill.custom {
  background: #f8fafc;
  color: var(--text-primary);
  border-color: var(--border-medium);
}

.dock-controls {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.feedback-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.16s var(--ease-out);
  margin-right: auto;
}

.feedback-chip.active {
  border-color: var(--accent-border);
  background: var(--accent-soft);
  color: var(--accent);
}

.feedback-chip input {
  margin: 0;
  accent-color: var(--accent);
}

.dock-btn-primary {
  padding-left: 14px;
  padding-right: 14px;
}

.api-missing-bar {
  padding: 9px 16px;
  background: var(--warn-soft);
  border-bottom: 1px solid var(--warn-border);
  color: #92400e;
  font-size: 12px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.api-missing-bar .btn {
  margin-left: auto;
}

/* Pipeline Stepper */
.pipeline-stepper {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 8px 16px;
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border-subtle);
  gap: 6px;
}

.stepper-item {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: 1;
  min-width: 0;
}

.stepper-item:last-child {
  flex: 0 0 auto;
}

.stepper-dot {
  width: 19px;
  height: 19px;
  border-radius: 50%;
  background: var(--bg-subtle);
  color: var(--text-muted);
  font-size: 10.5px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  transition: all 0.2s var(--ease-out);
}

.stepper-text {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-muted);
  white-space: nowrap;
  transition: color 0.2s ease;
}

.stepper-line {
  flex: 1;
  height: 2px;
  border-radius: 999px;
  background: var(--border-subtle);
  min-width: 12px;
  transition: background 0.25s ease;
}

.stepper-item.running .stepper-dot {
  background: var(--accent);
  color: #ffffff;
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18);
}
.stepper-item.running .stepper-text {
  color: var(--accent);
}

.stepper-item.completed .stepper-dot {
  background: var(--ok);
  color: #ffffff;
}
.stepper-item.completed .stepper-text {
  color: var(--text-primary);
}
.stepper-item.completed .stepper-line {
  background: var(--ok-border);
}

.stepper-item.warning .stepper-dot {
  background: var(--warn);
  color: #ffffff;
}
.stepper-item.warning .stepper-text {
  color: var(--warn);
}

.wf-error-bar {
  margin: 10px 16px 0;
  padding: 8px 11px;
  border-radius: 8px;
  background: var(--danger-soft);
  border: 1px solid var(--danger-border);
  color: var(--danger);
  font-size: 12px;
}

/* Clean Studio Viewport (no grid lines) */
.workflow-viewport {
  padding: 16px;
  background: linear-gradient(180deg, #f8fafc 0%, #f3f6fa 100%);
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.dag-stage {
  display: flex;
  flex-direction: column;
  align-items: center;
}

.dag-row-two {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 38px minmax(0, 1fr);
  align-items: stretch;
  width: 100%;
}

@media (max-width: 680px) {
  .dag-row-two {
    grid-template-columns: 1fr;
    gap: 10px;
  }
  .h-connector {
    display: none;
  }
}

.h-connector {
  display: flex;
  align-items: center;
  justify-content: center;
}

.v-connector,
.v-connector-sm {
  display: flex;
  justify-content: center;
  width: 100%;
}

.feedback-wrapper {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  position: relative;
}

.center-stack {
  display: flex;
  flex-direction: column;
  align-items: center;
  flex: 1;
  max-width: 416px;
}

.feedback-rail {
  display: flex;
  flex-direction: column;
  align-items: center;
  position: relative;
  margin-left: -2px;
  flex-shrink: 0;
}

.feedback-label {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-34%, -50%);
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  color: var(--text-muted);
  font-size: 10px;
  font-weight: 600;
  padding: 3px 7px;
  border-radius: 6px;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  box-shadow: var(--shadow-xs);
  transition: all 0.2s var(--ease-out);
}

.feedback-label.active {
  background: var(--warn-soft);
  border-color: var(--warn-border);
  color: var(--warn);
  box-shadow: 0 3px 10px rgba(217, 119, 6, 0.16);
}

/* Agent Nodes */
.agent-node {
  position: relative;
  width: 100%;
  text-align: left;
  background: var(--bg-surface);
  border: 1.5px solid var(--border-subtle);
  border-radius: 13px;
  padding: 12px 13px;
  cursor: pointer;
  box-shadow: var(--shadow-sm);
  display: flex;
  flex-direction: column;
  transition: transform 0.2s var(--ease-out), border-color 0.2s var(--ease-out),
    box-shadow 0.2s var(--ease-out), background 0.2s ease;
  overflow: hidden;
}

.agent-node-wide {
  max-width: 440px;
}

.agent-node:hover {
  border-color: var(--border-medium);
  transform: translateY(-2px);
  box-shadow: var(--shadow-md);
}

.agent-node.selected {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12), var(--shadow-sm);
}

.agent-node.node-running {
  border-color: var(--accent);
}

.agent-node.node-done {
  border-color: var(--ok-border);
}

.agent-node.node-warn {
  border-color: var(--warn-border);
}

/* Drag-and-Drop States */
.agent-node.drop-eligible {
  border: 1.5px dashed var(--accent);
  background: #f8fbff;
  box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.08), var(--shadow-sm);
}

.agent-node.drop-hover {
  border: 2px solid var(--accent);
  background: var(--accent-soft);
  transform: scale(1.018) translateY(-2px);
  box-shadow: var(--shadow-lift);
}

.agent-node.drop-eligible-text {
  border: 1.5px dashed var(--ok);
  background: #f4fdf9;
  box-shadow: 0 0 0 4px rgba(5, 150, 105, 0.08), var(--shadow-sm);
}

.agent-node.drop-hover-text {
  border: 2px solid var(--ok);
  background: var(--ok-soft);
  transform: scale(1.018) translateY(-2px);
  box-shadow: 0 12px 28px rgba(5, 150, 105, 0.16);
}

.agent-node.drop-wrong {
  border: 1.5px dashed var(--warn);
  background: var(--warn-soft);
}

.drop-overlay {
  position: absolute;
  inset: 0;
  z-index: 12;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 12px;
  text-align: center;
  font-size: 12px;
  font-weight: 700;
  backdrop-filter: blur(4px);
  pointer-events: none;
}

.drop-overlay.visual {
  background: rgba(239, 246, 255, 0.92);
  color: var(--accent);
}

.drop-overlay.text {
  background: rgba(236, 253, 245, 0.93);
  color: var(--ok);
}

.drop-overlay.wrong {
  background: rgba(255, 251, 235, 0.94);
  color: #92400e;
}

.overlay-fade-enter-active,
.overlay-fade-leave-active {
  transition: opacity 0.16s ease;
}
.overlay-fade-enter-from,
.overlay-fade-leave-to {
  opacity: 0;
}

/* Interactive Agent Input Slots */
.agent-slot {
  margin-top: 9px;
  border-radius: 9px;
  border: 1.5px dashed var(--border-medium);
  background: #f8fafc;
  padding: 7px 8px;
  transition: all 0.18s var(--ease-out);
}

.agent-slot.filled {
  border-style: solid;
  border-color: var(--border-subtle);
  background: #fbfcfe;
}

.agent-slot.eligible {
  border-color: var(--accent);
  background: #eff6ff;
}

.slot-empty {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 44px;
  font-size: 11.5px;
  font-weight: 500;
  color: var(--text-muted);
  cursor: pointer;
  transition: color 0.15s ease;
}

.slot-empty:hover {
  color: var(--accent);
}

.slot-img-wrap {
  display: flex;
  align-items: center;
  gap: 8px;
}

.slot-thumb {
  width: 58px;
  height: 44px;
  border-radius: 6px;
  object-fit: cover;
  flex-shrink: 0;
  border: 1px solid rgba(15, 23, 42, 0.08);
}

.slot-img-info {
  flex: 1;
  min-width: 0;
}

.slot-tag-row {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-wrap: wrap;
}

.slot-chip {
  font-size: 10px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 5px;
}

.visual-chip {
  background: var(--accent-soft);
  color: var(--accent);
}

.text-chip {
  background: var(--ok-soft);
  color: var(--ok);
}

.slot-outlet {
  font-size: 10px;
  color: var(--text-muted);
  font-weight: 600;
}

.slot-img-hint {
  margin-top: 3px;
  font-size: 10.5px;
  color: var(--text-muted);
}

.slot-text-wrap {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.slot-text-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}

.slot-caption-preview {
  font-size: 11.5px;
  color: var(--text-primary);
  line-height: 1.4;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.slot-actions {
  display: flex;
  align-items: center;
  gap: 3px;
  flex-shrink: 0;
}

.slot-icon-btn {
  width: 22px;
  height: 22px;
  border-radius: 6px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-surface);
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.14s ease;
}

.slot-icon-btn:hover:not(:disabled) {
  border-color: var(--accent);
  color: var(--accent);
  background: var(--accent-soft);
}

.slot-icon-btn.danger:hover:not(:disabled) {
  border-color: var(--danger-border);
  color: var(--danger);
  background: var(--danger-soft);
}

.slot-inline-editor {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.slot-textarea {
  width: 100%;
  border: 1px solid var(--accent);
  border-radius: 6px;
  padding: 5px 7px;
  font-size: 11.5px;
  line-height: 1.4;
  resize: vertical;
  background: #ffffff;
  color: var(--text-primary);
}

.slot-textarea:focus {
  outline: none;
  box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.14);
}

.slot-editor-bar {
  display: flex;
  justify-content: flex-end;
  gap: 5px;
}

.node-top {
  display: flex;
  align-items: center;
  gap: 9px;
}

.node-icon {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.node-icon-visual {
  background: #eff6ff;
  color: #2563eb;
}
.node-icon-text {
  background: #ecfdf5;
  color: #059669;
}
.node-icon-rag {
  background: #fffbeb;
  color: #d97706;
}
.node-icon-arb {
  background: #f1f5f9;
  color: #0f172a;
}

.node-meta {
  flex: 1;
  min-width: 0;
}

.node-name {
  font-size: 12.5px;
  font-weight: 700;
  color: var(--text-primary);
  display: flex;
  align-items: center;
  flex-wrap: wrap;
}

.node-sub {
  font-size: 11px;
  color: var(--text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.node-status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #cbd5e1;
  flex-shrink: 0;
  transition: background 0.2s ease, box-shadow 0.2s ease;
}

.node-status-dot.running {
  background: var(--accent);
  box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2);
}
.node-status-dot.completed {
  background: var(--ok);
}
.node-status-dot.warning {
  background: var(--warn);
}

.node-desc {
  margin-top: 8px;
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.45;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.node-foot {
  margin-top: auto;
  padding-top: 7px;
  margin-top: 8px;
  border-top: 1px dashed var(--border-subtle);
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: var(--text-muted);
}

.feedback-callout {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  background: var(--warn-soft);
  border: 1px solid var(--warn-border);
  color: #92400e;
  font-size: 12px;
}

/* Inspector Drawer */
.inspector-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-xs);
  overflow: hidden;
}

.inspector-header {
  padding: 9px 12px;
  background: var(--bg-subtle);
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.inspector-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-primary);
}

.inspector-empty {
  padding: 18px 14px;
  font-size: 12.5px;
  color: var(--text-muted);
  text-align: center;
  line-height: 1.55;
}

.inspector-body {
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
  max-height: 290px;
  overflow-y: auto;
}

.targeted-recheck-box {
  margin-top: 4px;
  padding: 9px 10px;
  border-radius: 8px;
  background: var(--warn-soft);
  border: 1px solid var(--warn-border);
}

.targeted-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 5px;
}

.targeted-summary {
  margin: 0;
  font-size: 12px;
  color: #78350f;
  line-height: 1.5;
}

.kv-row {
  display: grid;
  grid-template-columns: 82px 1fr;
  gap: 8px;
  align-items: start;
  font-size: 12.5px;
}

.kv-k {
  color: var(--text-muted);
  font-weight: 600;
  font-size: 11.5px;
  padding-top: 2px;
}

.kv-v {
  color: var(--text-primary);
}

.chip-list {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.chip {
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 1px 7px;
  font-size: 11.5px;
  color: var(--text-primary);
}

.query-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.query-item {
  background: #f8fafc;
  border: 1px solid var(--border-subtle);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 11.5px;
  color: var(--text-primary);
}

.round-block {
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 9px 10px;
  background: #fcfcfd;
}

.round-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 6px;
}

.round-meta {
  font-size: 11px;
  color: var(--text-muted);
}

.cand-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.cand-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}

.cand-title {
  flex: 1;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--text-secondary);
}

.cand-score {
  font-size: 11.5px;
  color: var(--text-muted);
  font-weight: 600;
}

.cand-score.pass {
  color: var(--ok);
}

.json-pre {
  margin: 0;
  padding: 12px;
  font-size: 11.5px;
  line-height: 1.5;
  max-height: 290px;
  overflow: auto;
  background: #0f172a;
  color: #e2e8f0;
}
</style>
