<script setup lang="ts">
import { ref, nextTick, computed, onMounted } from 'vue'

type Mode = 'single' | 'multi' | 'react'

interface Source {
  id: string
  book: string
  author: string
  location: string
  text: string
  chunk_index: number
}

interface Message {
  role: 'user' | 'assistant'
  content: string
  sources?: Source[]
  thinking?: string[]
  mode?: Mode
  loading?: boolean
}

const mode = ref<Mode>('single')
const sessionId = ref(`session-${Date.now()}`)
const input = ref('')
const messages = ref<Message[]>([])
const messagesEl = ref<HTMLElement | null>(null)
const stats = ref({ total_chunks: 0, status: '' })
const backendReady = ref(false)
const backendStatus = ref('后端启动中，请稍候...')

const pollReady = async () => {
  try {
    const r = await fetch('/api/stats', { signal: AbortSignal.timeout(2000) })
    if (r.ok) {
      const data = await r.json()
      if (data.ready) {
        backendReady.value = true
        stats.value = data
        return
      }
      backendStatus.value = '模型加载中，请稍候...'
    }
  } catch {
    backendStatus.value = '后端启动中，请稍候...'
  }
  setTimeout(pollReady, 2000)
}

const modeLabels: Record<Mode, string> = {
  single: '单轮对话',
  multi:  '多轮对话',
  react:  'ReAct Agent',
}

const modeDesc: Record<Mode, string> = {
  single: '每次独立检索，不保留历史',
  multi:  '记忆上下文，支持追问',
  react:  'Agent 自主选择检索策略，展示推理过程',
}

const switchMode = (m: Mode) => {
  mode.value = m
}

const clearSession = async () => {
  await fetch(`/api/session/${sessionId.value}/clear`, { method: 'POST' })
  messages.value = []
  sessionId.value = `session-${Date.now()}`
}

// Parse answer text into segments: plain text or citation numbers
type Segment = { type: 'text'; text: string } | { type: 'cite'; num: number }

function parseAnswer(text: string): Segment[] {
  const segments: Segment[] = []
  const regex = /\[(\d+)\]/g
  let last = 0
  let m: RegExpExecArray | null
  while ((m = regex.exec(text)) !== null) {
    if (m.index > last) segments.push({ type: 'text', text: text.slice(last, m.index) })
    segments.push({ type: 'cite', num: parseInt(m[1]) })
    last = m.index + m[0].length
  }
  if (last < text.length) segments.push({ type: 'text', text: text.slice(last) })
  return segments
}

const send = async () => {
  const q = input.value.trim()
  if (!q) return
  input.value = ''

  messages.value.push({ role: 'user', content: q })
  messages.value.push({ role: 'assistant', content: '', loading: true, mode: mode.value, sources: [], thinking: [] })
  const idx = messages.value.length - 1  // always access via index for Vue reactivity
  await scrollBottom()

  const msg = () => messages.value[idx]  // helper: always reads from reactive array

  try {
    const resp = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, mode: mode.value, session_id: sessionId.value }),
    })
    const reader = resp.body!.getReader()
    const decoder = new TextDecoder()
    let buf = ''

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buf += decoder.decode(value, { stream: true })
      const lines = buf.split('\n')
      buf = lines.pop() ?? ''

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue
        const event = JSON.parse(line.slice(6))

        if (event.type === 'status') {
          msg().content = event.text
        } else if (event.type === 'thinking') {
          msg().thinking!.push(event.text)
        } else if (event.type === 'result') {
          msg().content = event.answer
          msg().sources = event.sources
          msg().thinking = event.thinking
          msg().loading = false
        } else if (event.type === 'error') {
          msg().content = `错误：${event.message}`
          msg().loading = false
        } else if (event.type === 'done') {
          msg().loading = false
        }
        await scrollBottom()
      }
    }
  } catch (e: any) {
    msg().content = `请求失败：${e.message}`
    msg().loading = false
  }
}

const scrollBottom = async () => {
  await nextTick()
  messagesEl.value?.scrollTo({ top: messagesEl.value.scrollHeight, behavior: 'smooth' })
}

const onEnter = (e: KeyboardEvent) => {
  if (!e.shiftKey) { e.preventDefault(); send() }
}

const showThinking = ref<Record<number, boolean>>({})
const toggleThinking = (i: number) => { showThinking.value[i] = !showThinking.value[i] }

const showSources = ref<Record<number, boolean>>({})
const toggleSources = (i: number) => { showSources.value[i] = !showSources.value[i] }

onMounted(pollReady)
</script>

<template>
  <div class="layout">
    <!-- Backend loading overlay -->
    <div v-if="!backendReady" class="loading-overlay">
      <div class="loading-box">
        <div class="spinner"></div>
        <div class="loading-msg">{{ backendStatus }}</div>
        <div class="loading-sub">模型加载完成后自动就绪（约 20 秒）</div>
      </div>
    </div>
    <!-- Header -->
    <div class="header">
      <div class="title">
        <span class="icon">📚</span>
        <span>Kindle Knowledge RAG</span>
        <span v-if="stats.total_chunks > 0" class="badge">{{ stats.total_chunks }} 条笔记</span>
      </div>
      <div class="mode-tabs">
        <button
          v-for="m in (['single','multi','react'] as Mode[])"
          :key="m"
          :class="['tab', { active: mode === m }]"
          @click="switchMode(m)"
          :title="modeDesc[m]"
        >{{ modeLabels[m] }}</button>
      </div>
      <button class="clear-btn" @click="clearSession" title="清除对话历史">🗑 清除</button>
    </div>

    <!-- Mode description -->
    <div class="mode-banner">{{ modeDesc[mode] }}</div>

    <!-- Messages -->
    <div class="messages" ref="messagesEl">
      <div v-if="messages.length === 0" class="empty">
        <p>🔍 输入问题，从你的 Kindle 笔记中检索答案</p>
        <p class="hint">例：关于专注力的笔记 / 巴菲特说了什么 / 书中提到的复利原理</p>
      </div>

      <div v-for="(msg, i) in messages" :key="i" :class="['msg', msg.role]">
        <!-- User message -->
        <div v-if="msg.role === 'user'" class="bubble user-bubble">{{ msg.content }}</div>

        <!-- Assistant message -->
        <div v-else class="bubble assistant-bubble">
          <div v-if="msg.loading" class="loading-text">{{ msg.content || '思考中...' }}</div>
          <div v-else class="answer-text">
            <template v-for="(seg, si) in parseAnswer(msg.content)" :key="si">
              <span v-if="seg.type === 'text'">{{ seg.text }}</span>
              <span v-else class="cite-badge" :class="{ 'has-source': msg.sources && msg.sources[seg.num - 1] }">
                {{ seg.num }}
                <span v-if="msg.sources && msg.sources[seg.num - 1]" class="cite-tooltip">
                  <span class="cite-tooltip-book">《{{ msg.sources[seg.num - 1].book }}》</span>
                  {{ msg.sources[seg.num - 1].text }}
                </span>
              </span>
            </template>
          </div>

          <!-- ReAct thinking steps -->
          <div v-if="msg.thinking && msg.thinking.length > 0" class="thinking-section">
            <button class="thinking-toggle" @click="toggleThinking(i)">
              {{ showThinking[i] ? '▲ 隐藏推理过程' : '▼ 查看推理过程' }}
            </button>
            <div v-if="showThinking[i]" class="thinking-steps">
              <div v-for="(step, j) in msg.thinking" :key="j" :class="['step', stepClass(step)]">
                {{ step }}
              </div>
            </div>
          </div>

          <!-- Sources -->
          <div v-if="!msg.loading && msg.sources && msg.sources.length > 0" class="sources">
            <div class="sources-header">
              <span class="sources-title">📖 来源</span>
              <button class="expand-btn" @click="toggleSources(i)">
                {{ showSources[i] ? '收起原文 ▲' : '查看原文 ▼' }}
              </button>
            </div>
            <div v-if="!showSources[i]">
              <div v-for="book in [...new Set(msg.sources.map(s => s.book))]" :key="book" class="source-row">
                <span class="source-book">《{{ book }}》</span>
              </div>
            </div>
            <div v-else class="source-full-list">
              <div v-for="(s, si) in msg.sources" :key="s.id" class="source-full-item">
                <div class="source-full-header">
                  <span class="source-num">{{ si + 1 }}</span>
                  <span class="source-full-book">《{{ s.book }}》</span>
                </div>
                <div class="source-full-text">{{ s.text }}</div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Input -->
    <div class="input-area">
      <textarea
        v-model="input"
        placeholder="输入问题… (Enter 发送，Shift+Enter 换行)"
        rows="2"
        @keydown.enter="onEnter"
      />
      <button :disabled="!input.trim()" @click="send">发送</button>
    </div>
  </div>
</template>

<script lang="ts">
// Helper outside setup
function stepClass(step: string): string {
  if (step.startsWith('Thought:')) return 'thought'
  if (step.startsWith('Action:')) return 'action'
  if (step.startsWith('Observation:')) return 'observation'
  if (step.startsWith('Final Answer:')) return 'final'
  return ''
}
export { stepClass }
</script>

<style scoped>
.layout {
  display: flex; flex-direction: column; height: 100vh; max-width: 900px;
  margin: 0 auto; background: #fff; box-shadow: 0 0 20px rgba(0,0,0,.08);
}
.header {
  display: flex; align-items: center; gap: 12px;
  padding: 14px 20px; border-bottom: 1px solid #eee;
  position: sticky; top: 0; background: #fff; z-index: 10;
}
.title { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 16px; flex: 1; }
.icon { font-size: 20px; }
.badge { background: #e8f4fd; color: #1677ff; padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 500; }
.mode-tabs { display: flex; gap: 4px; }
.tab {
  padding: 5px 12px; border: 1.5px solid #ddd; border-radius: 16px;
  font-size: 13px; cursor: pointer; background: #fff; color: #555;
  transition: all .15s;
}
.tab.active { border-color: #1677ff; color: #1677ff; font-weight: 600; }
.tab:hover:not(.active) { border-color: #aaa; }
.clear-btn {
  padding: 5px 10px; border: 1px solid #ddd; border-radius: 6px;
  font-size: 12px; cursor: pointer; background: #fff; color: #888;
}
.clear-btn:hover { background: #fee; color: #e53e3e; border-color: #e53e3e; }

.mode-banner {
  background: #f8faff; border-bottom: 1px solid #eef;
  padding: 6px 20px; font-size: 12px; color: #888;
}

.messages {
  flex: 1; overflow-y: auto; padding: 20px;
  display: flex; flex-direction: column; gap: 16px;
}
.empty { text-align: center; color: #bbb; margin-top: 80px; }
.empty p { margin: 8px 0; font-size: 15px; }
.hint { font-size: 13px !important; }

.msg { display: flex; }
.msg.user { justify-content: flex-end; }
.msg.assistant { justify-content: flex-start; }

.bubble { max-width: 78%; border-radius: 12px; padding: 12px 16px; font-size: 14px; line-height: 1.7; }
.user-bubble { background: #1677ff; color: #fff; border-bottom-right-radius: 4px; }
.assistant-bubble { background: #f5f6fa; color: #222; border-bottom-left-radius: 4px; }

.loading-text { color: #888; font-style: italic; }
.answer-text { white-space: pre-wrap; }

.thinking-section { margin-top: 10px; border-top: 1px solid #e0e0e0; padding-top: 8px; }
.thinking-toggle {
  font-size: 12px; color: #888; background: none; border: none;
  cursor: pointer; padding: 0; text-decoration: underline;
}
.thinking-steps { margin-top: 8px; display: flex; flex-direction: column; gap: 4px; }
.step { font-size: 12px; padding: 4px 8px; border-radius: 4px; font-family: monospace; white-space: pre-wrap; }
.thought { background: #fffbe6; color: #7c5a00; }
.action { background: #e6f4ff; color: #003a8c; }
.observation { background: #f6ffed; color: #135200; }
.final { background: #fff0f6; color: #520339; font-weight: 600; }

.loading-overlay {
  position: fixed; inset: 0; background: rgba(255,255,255,.92);
  display: flex; align-items: center; justify-content: center;
  z-index: 999;
}
.loading-box { text-align: center; }
.spinner {
  width: 40px; height: 40px; margin: 0 auto 16px;
  border: 3px solid #e8f4fd; border-top-color: #1677ff;
  border-radius: 50%; animation: spin .8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.loading-msg { font-size: 16px; font-weight: 600; color: #333; margin-bottom: 8px; }
.loading-sub { font-size: 13px; color: #aaa; }

.cite-badge {
  display: inline-flex; align-items: center; justify-content: center;
  min-width: 16px; height: 16px; padding: 0 4px;
  background: #e8f4fd; color: #1677ff;
  border-radius: 10px; font-size: 11px; font-weight: 700;
  cursor: default; vertical-align: super; line-height: 1;
  position: relative; margin: 0 1px;
}
.cite-badge.has-source { cursor: help; }
.cite-tooltip {
  display: none;
  position: absolute; bottom: calc(100% + 6px); left: 50%;
  transform: translateX(-50%);
  background: #1a1a2e; color: #eee;
  font-size: 12px; font-weight: 400; line-height: 1.6;
  padding: 10px 14px; border-radius: 8px;
  width: 280px; white-space: pre-wrap;
  box-shadow: 0 4px 16px rgba(0,0,0,.3);
  z-index: 100; pointer-events: none;
}
.cite-tooltip::after {
  content: ''; position: absolute; top: 100%; left: 50%;
  transform: translateX(-50%);
  border: 6px solid transparent; border-top-color: #1a1a2e;
}
.cite-tooltip-book { display: block; color: #7eb8f7; font-weight: 600; margin-bottom: 4px; }
.cite-badge.has-source:hover .cite-tooltip { display: block; }

.sources { margin-top: 10px; border-top: 1px solid #e8e8e8; padding-top: 8px; }
.sources-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
.sources-title { font-size: 11px; color: #aaa; font-weight: 600; }
.expand-btn {
  font-size: 11px; color: #1677ff; background: none; border: none;
  cursor: pointer; padding: 0; text-decoration: none;
}
.expand-btn:hover { opacity: .75; }
.source-row { margin-bottom: 3px; }
.source-book { font-size: 12px; color: #666; }

.source-full-list { display: flex; flex-direction: column; gap: 10px; margin-top: 4px; }
.source-full-item { background: #fafafa; border: 1px solid #eee; border-radius: 8px; padding: 10px 12px; }
.source-full-header { display: flex; align-items: center; gap: 6px; margin-bottom: 6px; }
.source-full-book { font-size: 12px; color: #1677ff; font-weight: 600; }
.source-full-text { font-size: 13px; color: #444; line-height: 1.7; white-space: pre-wrap; }

.input-area {
  display: flex; gap: 10px; padding: 16px 20px;
  border-top: 1px solid #eee; background: #fff;
}
textarea {
  flex: 1; padding: 10px 14px; border: 1.5px solid #ddd; border-radius: 8px;
  font-size: 14px; resize: none; outline: none; font-family: inherit;
  transition: border-color .2s;
}
textarea:focus { border-color: #1677ff; }
button {
  padding: 10px 20px; background: #1677ff; color: #fff;
  border: none; border-radius: 8px; font-size: 14px;
  font-weight: 600; cursor: pointer; align-self: flex-end;
}
button:hover { background: #0958d9; }
button:disabled { background: #ccc; cursor: not-allowed; }
</style>
