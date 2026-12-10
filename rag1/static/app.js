const mount = document.getElementById('app');
const admin = mount.hasAttribute('data-admin');
const MAX_CHATS = 3;
const MAX_BATCH_QUESTIONS = admin ? 200 : 10;
const STORAGE_KEY = admin ? 'rag1.admin_workspace.v2' : 'rag1.user_workspace.v2';
const BATCH_STORAGE_KEY = admin ? 'rag1.admin_batch.v1' : 'rag1.user_batch.v1';
const CLIENT_ID_KEY = 'rag1.client_id.v1';
const modes = { lexical: 'BM25', hybrid: 'Гибрид' };
const indexStates = {
  cancelled: 'Индексация остановлена',
  error: 'Последняя индексация завершилась с ошибкой',
};

const chatAbortControllers = new Map();
let batchAbortController = null;

function parseBatchRows(rawText) {
  const text = (rawText || '').replace(/\r\n?/g, '\n');
  if (!text.trim()) return [];
  const rows = [];
  let row = [];
  let cell = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }
    if (ch === '"' && !cell.length) {
      inQuotes = true;
    } else if (ch === '\t' || ch === ';') {
      row.push(cell);
      cell = '';
    } else if (ch === '\n') {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = '';
    } else {
      cell += ch;
    }
  }
  if (cell.length || row.length) {
    row.push(cell);
    rows.push(row);
  }

  const out = [];
  for (const r of rows) {
    const firstNonEmpty = r.map(c => c.replace(/\s+/g, ' ').trim()).find(Boolean);
    if (firstNonEmpty) out.push(firstNonEmpty);
  }
  return out;
}

function decodeSpreadsheetText(buffer) {
  const utf8 = new TextDecoder('utf-8', { fatal: false }).decode(buffer);
  if (!utf8.includes('\uFFFD')) return utf8;
  try {
    return new TextDecoder('windows-1251').decode(buffer);
  } catch {
    return utf8;
  }
}

function csvCell(value) {
  const s = String(value ?? '').replace(/\r\n?/g, '\n');
  return '"' + s.replace(/"/g, '""') + '"';
}

function tsvCell(value) {
  const s = String(value ?? '').replace(/\r\n?/g, '\n').trim();
  if (/[\t\n"]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
  return s;
}

function loadBatchState() {
  try {
    const raw = window.localStorage.getItem(BATCH_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(item => item && typeof item.question === 'string' && item.question.trim())
      .slice(0, MAX_BATCH_QUESTIONS)
      .map(item => ({
        id: typeof item.id === 'string' ? item.id : makeUid('bq'),
        question: item.question,
        status: item.status === 'running' ? 'stopped' : (item.status || 'queued'),
        answer: typeof item.answer === 'string' ? item.answer : '',
        error: typeof item.error === 'string' ? item.error : '',
        sources: Array.isArray(item.sources) ? item.sources : [],
        elapsed: typeof item.elapsed === 'number' ? item.elapsed : null,
      }));
  } catch {
    return [];
  }
}

function makeUid(prefix) {
  if (window.crypto && typeof window.crypto.randomUUID === 'function') {
    return prefix + '-' + window.crypto.randomUUID().slice(0, 8);
  }
  return prefix + '-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 6);
}

function formatTime(ms) {
  if (!Number.isFinite(ms)) return '';
  return ms >= 1000 ? (ms / 1000).toFixed(1) + ' с' : Math.round(ms) + ' мс';
}

function buildChatTitle(question) {
  const clean = (question || '').replace(/\s+/g, ' ').trim();
  if (!clean) return 'Новый чат';
  return clean.length > 42 ? clean.slice(0, 41).trimEnd() + '…' : clean;
}

function createEmptyChat() {
  const now = Date.now();
  return {
    id: makeUid('chat'),
    title: 'Новый чат',
    createdAt: now,
    updatedAt: now,
    draft: '',
    turns: [],
    pending: false,
  };
}

function sanitizeLoadedChats(rawChats) {
  if (!Array.isArray(rawChats) || !rawChats.length) return [createEmptyChat()];
  const result = [];
  for (const item of rawChats.slice(0, MAX_CHATS)) {
    if (!item || typeof item !== 'object') continue;
    const turns = Array.isArray(item.turns)
      ? item.turns
          .filter(t => t && typeof t.question === 'string')
          .map(t => ({
            id: typeof t.id === 'string' || typeof t.id === 'number' ? t.id : makeUid('turn'),
            question: t.question,
            pending: false,
            stopped: Boolean(t.stopped),
            answer: typeof t.answer === 'string' ? t.answer : '',
            error: t.pending && !t.answer && !t.error ? 'Запрос был прерван при обновлении страницы.' : (typeof t.error === 'string' ? t.error : ''),
            model: typeof t.model === 'string' ? t.model : '',
            sources: Array.isArray(t.sources) ? t.sources : [],
            stages: Array.isArray(t.stages) ? t.stages : [],
            elapsed: typeof t.elapsed === 'number' ? t.elapsed : null,
          }))
      : [];
    result.push({
      id: typeof item.id === 'string' ? item.id : makeUid('chat'),
      title: typeof item.title === 'string' && item.title.trim() ? item.title : 'Новый чат',
      createdAt: typeof item.createdAt === 'number' ? item.createdAt : Date.now(),
      updatedAt: typeof item.updatedAt === 'number' ? item.updatedAt : Date.now(),
      draft: typeof item.draft === 'string' ? item.draft : '',
      turns,
      pending: false,
    });
  }
  return result.length ? result : [createEmptyChat()];
}

function loadWorkspace() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      const initial = createEmptyChat();
      return { chats: [initial], activeChatId: initial.id };
    }
    const parsed = JSON.parse(raw);
    const chats = sanitizeLoadedChats(parsed?.chats);
    const activeExists = chats.some(c => c.id === parsed?.activeChatId);
    return {
      chats,
      activeChatId: activeExists ? parsed.activeChatId : chats[0].id,
    };
  } catch {
    const initial = createEmptyChat();
    return { chats: [initial], activeChatId: initial.id };
  }
}

function getClientId() {
  try {
    const existing = window.localStorage.getItem(CLIENT_ID_KEY);
    if (existing && /^[A-Za-z0-9_-]{6,40}$/.test(existing)) return existing;
    const generated = makeUid('cli');
    window.localStorage.setItem(CLIENT_ID_KEY, generated);
    return generated;
  } catch {
    return makeUid('cli');
  }
}

const CLIENT_ID = getClientId();

async function request(url, payload, signal) {
  const headers = { 'X-Client-Id': CLIENT_ID };
  if (admin) headers['X-Client-Role'] = 'admin';
  const options = { signal, headers };
  if (payload !== undefined) {
    options.method = 'POST';
    headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Ошибка сервера (HTTP ' + response.status + ')');
  }
  return response;
}

async function readStream(url, payload, onEvent, signal) {
  const response = await request(url, payload, signal);
  if (!response.body) throw new Error('Браузер не поддерживает потоковые ответы.');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  function dispatch(block) {
    if (!block.trim()) return;
    let name = '';
    const lines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith('event:')) name = line.slice(6).trim();
      if (line.startsWith('data:')) lines.push(line.slice(5).trimStart());
    }
    if (name && lines.length) onEvent(name, JSON.parse(lines.join('\n')));
  }

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop();
      for (const block of blocks) dispatch(block);
    }
    dispatch(buffer + decoder.decode());
  } finally {
    try {
      await reader.cancel();
    } catch { /* ignore cancel errors on aborted streams */ }
    reader.releaseLock();
  }
}

function recordStage(stages, stage) {
  if (!stage?.id) return;
  const previous = stages.findIndex(item => item.id === stage.id);
  if (previous < 0) stages.push(stage);
  else stages[previous] = stage;
}

const StageList = {
  props: ['stages', 'title', 'elapsed', 'expanded'],
  methods: { formatTime },
  template: `
    <details v-if="stages?.length" class="disclosure stages" :open="expanded">
      <summary>
        <span>{{ title }}</span>
        <span v-if="formatTime(elapsed)" class="meta-pill">{{ formatTime(elapsed) }}</span>
      </summary>
      <ul>
        <li v-for="stage in stages" :key="stage.id">
          <span class="stage-dot" :data-status="stage.status" aria-hidden="true"></span>
          <span class="stage-name">{{ stage.label || stage.id }}<small v-if="stage.detail">{{ stage.detail }}</small></span>
          <small class="stage-time">{{ stage.status === 'running' ? 'В работе' : formatTime(stage.duration_ms) }}</small>
        </li>
      </ul>
    </details>`,
};

const initialWorkspace = loadWorkspace();

Vue.createApp({
  components: { StageList },
  directives: {
    markdown: {
      mounted: (el, binding) => renderMarkdown(el, binding.value),
      updated: (el, binding) => {
        if (binding.value !== binding.oldValue) renderMarkdown(el, binding.value);
      },
    },
  },
  data: () => ({
    admin,
    favicon: document.querySelector('link[rel="icon"]')?.href,
    modes,
    maxChats: MAX_CHATS,
    maxBatchQuestions: MAX_BATCH_QUESTIONS,
    chats: initialWorkspace.chats,
    activeChatId: initialWorkspace.activeChatId,
    mainView: 'chat',
    batchInput: '',
    batchItems: loadBatchState(),
    batchRunning: false,
    batchError: '',
    batchCopied: '',
    sidebarOpen: typeof window !== 'undefined' ? window.innerWidth >= 960 : true,
    sidebarTab: admin ? 'index' : 'chats',
    composing: false,
    follow: true,
    copied: '',
    copyError: '',
    health: 'checking',
    healthDetail: '',
    healthPending: false,
    monitor: {},
    monitorError: '',
    monitorPending: false,
    poll: 0,
    path: '',
    mode: 'hybrid',
    ocr: false,
    restoredForm: false,
    indexing: false,
    stages: [],
    stopPending: false,
    resetPending: false,
    heartbeatPoll: 0,
    indexNotice: '',
    indexError: false,
    persistTimer: 0,
  }),
  computed: {
    activeChat() {
      return this.chats.find(c => c.id === this.activeChatId) || this.chats[0];
    },
    turns() {
      return this.activeChat ? this.activeChat.turns : [];
    },
    answering() {
      return Boolean(this.activeChat && this.activeChat.pending);
    },
    canCreateChat() {
      return this.chats.length < this.maxChats;
    },
    parsedBatchQuestions() {
      return parseBatchRows(this.batchInput);
    },
    batchDoneCount() {
      return this.batchItems.filter(i => i.status === 'done').length;
    },
    batchErrorCount() {
      return this.batchItems.filter(i => i.status === 'error').length;
    },
    batchPendingCount() {
      return this.batchItems.filter(i => i.status === 'queued' || i.status === 'stopped' || i.status === 'error').length;
    },
    batchHasAnswers() {
      return this.batchItems.some(i => i.answer);
    },
    healthLabel() {
      return {
        checking: 'LM Studio…',
        ok: 'LM Studio онлайн',
        offline: 'LM Studio офлайн',
        error: 'Сервер недоступен',
      }[this.health];
    },
    indexBusy() {
      return this.indexing || this.monitor.indexing;
    },
    indexSummary() {
      return this.monitor.summary;
    },
    indexCaption() {
      if (this.monitor.stopping) return 'Остановка после текущего шага…';
      if (this.indexBusy) return 'Индексация выполняется';
      return this.indexNotice || indexStates[this.monitor.index_result] || '';
    },
    indexStages() {
      if (this.indexing || (this.indexNotice && this.stages.length && !this.monitor.indexing)) return this.stages;
      if (this.monitor.stages?.length) return this.monitor.stages;
      return this.indexSummary?.stages || [];
    },
    usageStats() {
      return this.monitor.monitor || {
        online_users: 0,
        online_public: 0,
        online_local: 0,
        active_answers: this.monitor.active_answers || 0,
        total_requests: 0,
        completed_requests: 0,
        cancelled_requests: 0,
        error_requests: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        total_tokens: 0,
        uptime_seconds: 0,
        clients: [],
      };
    },
  },
  watch: {
    activeChatId() {
      this.follow = true;
      this.schedulePersist();
      this.$nextTick(() => {
        this.resizeDraft();
        this.jumpToLatest();
      });
    },
  },
  mounted() {
    this.refreshHealth();
    if (this.admin) {
      this.refreshAdmin();
      this.poll = window.setInterval(() => this.refreshAdmin(), 2500);
    } else {
      this.heartbeatPoll = window.setInterval(() => {
        if (!document.hidden) this.refreshHealth();
      }, 25000);
    }
    this.$nextTick(() => this.resizeDraft());
  },
  beforeUnmount() {
    window.clearInterval(this.poll);
    window.clearInterval(this.heartbeatPoll);
    window.clearTimeout(this.persistTimer);
    if (batchAbortController) batchAbortController.abort();
    for (const ctrl of chatAbortControllers.values()) ctrl.abort();
    chatAbortControllers.clear();
  },
  methods: {
    formatTime,
    formatInt(n) {
      return Number(n || 0).toLocaleString('ru-RU');
    },
    formatIdle(seconds) {
      const s = Math.max(0, Number(seconds || 0));
      if (s < 10) return 'Сейчас';
      if (s < 60) return s + ' с назад';
      const m = Math.floor(s / 60);
      if (m < 60) return m + ' м назад';
      return Math.floor(m / 60) + ' ч назад';
    },
    formatUptime(seconds) {
      const s = Math.max(0, Number(seconds || 0));
      if (s < 60) return s + ' с';
      const m = Math.floor(s / 60);
      if (m < 60) return m + ' м';
      const h = Math.floor(m / 60);
      return h + ' ч ' + (m % 60) + ' м';
    },
    async resetUsage() {
      if (this.resetPending) return;
      this.resetPending = true;
      try {
        const data = await (await request('/api/admin/usage/reset', {})).json();
        if (data?.monitor) this.monitor.monitor = data.monitor;
      } catch (error) {
        this.monitorError = 'Не удалось сбросить счётчики. ' + error.message;
      } finally {
        this.resetPending = false;
      }
    },
    isMobile() {
      return typeof window !== 'undefined' && window.innerWidth < 960;
    },
    schedulePersist() {
      window.clearTimeout(this.persistTimer);
      this.persistTimer = window.setTimeout(() => this.persistWorkspace(), 180);
    },
    persistWorkspace() {
      try {
        const payload = {
          activeChatId: this.activeChatId,
          chats: this.chats.slice(0, this.maxChats).map(chat => ({
            id: chat.id,
            title: chat.title,
            createdAt: chat.createdAt,
            updatedAt: chat.updatedAt,
            draft: chat.draft,
            turns: chat.turns.map(t => ({
              id: t.id,
              question: t.question,
              pending: Boolean(t.pending),
              stopped: Boolean(t.stopped),
              answer: t.answer || '',
              error: t.error || '',
              model: t.model || '',
              sources: Array.isArray(t.sources) ? t.sources : [],
              stages: Array.isArray(t.stages) ? t.stages : [],
              elapsed: t.elapsed ?? null,
            })),
          })),
        };
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
      } catch {
        // Ignore quota / storage access errors
      }
    },
    toggleSidebar() {
      this.sidebarOpen = !this.sidebarOpen;
    },
    closeMobileSidebar() {
      if (this.isMobile()) this.sidebarOpen = false;
    },
    createNewChat() {
      if (!this.canCreateChat) return;
      const fresh = createEmptyChat();
      this.chats.unshift(fresh);
      this.activeChatId = fresh.id;
      this.mainView = 'chat';
      this.sidebarTab = 'chats';
      this.closeMobileSidebar();
      this.persistWorkspace();
      this.$nextTick(() => this.$refs.input?.focus({ preventScroll: true }));
    },
    selectChat(chatId) {
      if (!this.chats.some(c => c.id === chatId)) return;
      this.activeChatId = chatId;
      this.mainView = 'chat';
      this.sidebarTab = 'chats';
      this.closeMobileSidebar();
      this.$nextTick(() => this.$refs.input?.focus({ preventScroll: true }));
    },
    openBatchView() {
      this.mainView = 'batch';
      this.closeMobileSidebar();
    },
    openChatView() {
      this.mainView = 'chat';
      this.$nextTick(() => this.$refs.input?.focus({ preventScroll: true }));
    },
    persistBatch() {
      try {
        const clean = this.batchItems.slice(0, this.maxBatchQuestions).map(item => ({
          id: item.id,
          question: item.question,
          status: item.status === 'running' ? 'stopped' : item.status,
          answer: item.answer || '',
          error: item.error || '',
          sources: Array.isArray(item.sources) ? item.sources : [],
          elapsed: item.elapsed ?? null,
        }));
        window.localStorage.setItem(BATCH_STORAGE_KEY, JSON.stringify(clean));
      } catch {
        // Ignore storage quota errors
      }
    },
    async onBatchFileSelected(event) {
      const file = event.target?.files?.[0];
      if (!file) return;
      this.batchError = '';
      try {
        const lower = file.name.toLowerCase();
        if (lower.endsWith('.xlsx')) {
          if (!this.admin) {
            throw new Error('В гостевом режиме поддерживается вставка из Excel или файлы .csv / .txt.');
          }
          const headers = { 'Content-Type': 'application/octet-stream', 'X-Client-Id': CLIENT_ID, 'X-Client-Role': 'admin' };
          const resp = await fetch('/api/admin/parse-xlsx', { method: 'POST', headers, body: file });
          if (!resp.ok) {
            const err = await resp.json().catch(() => null);
            throw new Error(typeof err?.detail === 'string' ? err.detail : 'Не удалось прочитать .xlsx');
          }
          const data = await resp.json();
          const lines = Array.isArray(data?.questions) ? data.questions : [];
          if (!lines.length) throw new Error('В первом листе Excel не найдено ни одного вопроса.');
          this.batchInput = lines.join('\n');
        } else {
          const buf = await file.arrayBuffer();
          const decoded = decodeSpreadsheetText(buf);
          const rows = parseBatchRows(decoded);
          if (!rows.length) throw new Error('Файл пуст или не содержит текстовых строк.');
          this.batchInput = rows.join('\n');
        }
      } catch (error) {
        this.batchError = error.message;
      } finally {
        event.target.value = '';
      }
    },
    async askSingleBatchItem(item) {
      batchAbortController = new AbortController();
      Object.assign(item, { status: 'running', answer: '', error: '', sources: [], elapsed: null });
      let received = false;
      const t0 = performance.now();
      try {
        const payload = { question: item.question };
        if (admin) payload.mode = this.mode;
        await readStream('/api/ask/stream', payload, (event, data) => {
          if (event === 'token' && typeof data.text === 'string') item.answer += data.text;
          if (event === 'sources' && Array.isArray(data.sources)) item.sources = data.sources;
          if (event === 'done' && typeof data.answer === 'string') {
            received = true;
            item.answer = data.answer;
            item.sources = data.sources || item.sources;
            item.elapsed = data.total_ms ?? Math.round(performance.now() - t0);
            item.status = 'done';
          }
          if (event === 'error') {
            item.error = data.detail || 'Не удалось получить ответ.';
            item.answer = data.partial_answer || item.answer;
            item.elapsed = data.elapsed_ms ?? Math.round(performance.now() - t0);
            item.status = 'error';
          }
        }, batchAbortController.signal);
        if (!received && item.status === 'running' && !batchAbortController.signal.aborted) {
          throw new Error('Поток ответа прервался.');
        }
      } catch (error) {
        if (error && error.name === 'AbortError') {
          item.status = 'stopped';
        } else {
          item.status = 'error';
          item.error = error.message;
        }
      } finally {
        batchAbortController = null;
        this.persistBatch();
      }
    },
    async runBatchLoop() {
      if (this.batchRunning) return;
      this.batchRunning = true;
      this.batchError = '';
      try {
        for (const item of this.batchItems) {
          if (!this.batchRunning) break;
          if (item.status !== 'queued') continue;
          await this.askSingleBatchItem(item);
          if (!this.batchRunning || item.status === 'stopped') break;
        }
      } finally {
        this.batchRunning = false;
        this.persistBatch();
      }
    },
    async startBatch() {
      if (this.batchRunning) return;
      this.batchError = '';
      const questions = this.parsedBatchQuestions;
      if (!questions.length) {
        this.batchError = 'Вставьте вопросы (по одному в строке) или загрузите файл.';
        return;
      }
      if (questions.length > this.maxBatchQuestions) {
        this.batchError = 'Слишком много вопросов за один раз (' + questions.length + '). Максимум: ' + this.maxBatchQuestions + '.';
        return;
      }
      this.batchItems = questions.map(q => Vue.reactive({
        id: makeUid('bq'),
        question: q,
        status: 'queued',
        answer: '',
        error: '',
        sources: [],
        elapsed: null,
      }));
      this.persistBatch();
      await this.runBatchLoop();
    },
    async resumeBatch() {
      if (this.batchRunning) return;
      let queuedAny = false;
      for (const item of this.batchItems) {
        if (item.status === 'stopped' || item.status === 'error' || item.status === 'queued') {
          item.status = 'queued';
          item.error = '';
          queuedAny = true;
        }
      }
      if (queuedAny) {
        this.persistBatch();
        await this.runBatchLoop();
      }
    },
    stopBatch() {
      this.batchRunning = false;
      if (batchAbortController) batchAbortController.abort();
      for (const item of this.batchItems) {
        if (item.status === 'queued' || item.status === 'running') item.status = 'stopped';
      }
      this.persistBatch();
    },
    async retryBatchItem(item) {
      if (this.batchRunning) return;
      this.batchRunning = true;
      try {
        await this.askSingleBatchItem(item);
      } finally {
        this.batchRunning = false;
      }
    },
    removeBatchItem(itemId) {
      if (this.batchRunning) return;
      this.batchItems = this.batchItems.filter(i => i.id !== itemId);
      this.persistBatch();
    },
    clearBatch() {
      if (this.batchRunning) return;
      this.batchItems = [];
      this.batchInput = '';
      this.batchError = '';
      this.persistBatch();
    },
    batchStatusLabel(item) {
      if (item.status === 'queued') return 'В очереди';
      if (item.status === 'running') return 'Генерируется…';
      if (item.status === 'done') return item.elapsed ? ('Готово · ' + formatTime(item.elapsed)) : 'Готово';
      if (item.status === 'stopped') return 'Остановлено';
      return 'Ошибка';
    },
    formatSourcesInline(sources) {
      if (!Array.isArray(sources) || !sources.length) return '';
      return sources.map(s => '[' + s.id + '] ' + s.filename + ' (стр. ' + s.page_number + ')').join('; ');
    },
    formatSourcesText(sources) {
      if (!Array.isArray(sources) || !sources.length) return '';
      return sources.map(s => {
        const header = '[' + s.id + '] ' + s.filename + ' (стр. ' + s.page_number + ')';
        const chunk = String(s.text ?? '').trim();
        return chunk ? (header + ':\n' + chunk) : header;
      }).join('\n\n');
    },
    formatSourcesMarkdown(sources) {
      if (!Array.isArray(sources) || !sources.length) return '';
      return sources.map(s => {
        const header = '**[' + s.id + '] ' + s.filename + ' · стр. ' + s.page_number + '**';
        const chunk = String(s.text ?? '').trim();
        if (!chunk) return '> ' + header;
        const quoted = chunk.replace(/\r\n?/g, '\n').split('\n').map(line => '> ' + line).join('\n');
        return '> ' + header + '\n>\n' + quoted;
      }).join('\n\n');
    },
    downloadFile(filename, content, mime) {
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    exportBatchCsv() {
      const header = ['№', 'Вопрос', 'Ответ', 'Источники (текст)', 'Статус'].map(csvCell).join(';');
      const lines = this.batchItems.map((item, idx) => [
        csvCell(idx + 1),
        csvCell(item.question),
        csvCell(item.answer || item.error || ''),
        csvCell(this.formatSourcesText(item.sources)),
        csvCell(this.batchStatusLabel(item)),
      ].join(';'));
      this.downloadFile('pdfr-answers.csv', '\uFEFF' + [header, ...lines].join('\r\n'), 'text/csv;charset=utf-8');
    },
    exportBatchMd() {
      const blocks = this.batchItems.map((item, idx) => {
        const src = this.formatSourcesMarkdown(item.sources);
        const body = item.answer || ('_Ошибка: ' + (item.error || 'нет ответа') + '_');
        return '## ' + (idx + 1) + '. ' + item.question + '\n\n' + body + (src ? '\n\n### Источники\n\n' + src : '');
      });
      this.downloadFile('pdfr-answers.md', blocks.join('\n\n---\n\n'), 'text/markdown;charset=utf-8');
    },
    async copyBatchTsv() {
      const header = ['Вопрос', 'Ответ', 'Источники (текст)'].map(tsvCell).join('\t');
      const lines = this.batchItems.map(item => [
        tsvCell(item.question),
        tsvCell(item.answer || item.error || ''),
        tsvCell(this.formatSourcesText(item.sources)),
      ].join('\t'));
      try {
        await navigator.clipboard.writeText([header, ...lines].join('\r\n'));
        this.batchCopied = 'tsv';
        window.setTimeout(() => { if (this.batchCopied === 'tsv') this.batchCopied = ''; }, 1800);
      } catch {
        this.batchError = 'Не удалось скопировать таблицу в буфер обмена.';
      }
    },
    async copyBatchItem(item, withSources = false) {
      try {
        const src = withSources ? this.formatSourcesText(item.sources) : '';
        const text = src ? (item.answer + '\n\nИсточники:\n' + src) : item.answer;
        await navigator.clipboard.writeText(text);
        const key = withSources ? (item.id + ':src') : item.id;
        this.batchCopied = key;
        window.setTimeout(() => { if (this.batchCopied === key) this.batchCopied = ''; }, 1800);
      } catch {
        this.batchError = 'Не удалось скопировать ответ.';
      }
    },
    deleteChat(chatId) {
      const idx = this.chats.findIndex(c => c.id === chatId);
      if (idx < 0) return;

      const activeCtrl = chatAbortControllers.get(chatId);
      if (activeCtrl) {
        activeCtrl.abort();
        chatAbortControllers.delete(chatId);
      }

      if (this.chats.length === 1) {
        const replacement = createEmptyChat();
        this.chats.splice(0, 1, replacement);
        this.activeChatId = replacement.id;
      } else {
        this.chats.splice(idx, 1);
        if (this.activeChatId === chatId) {
          const next = this.chats[Math.min(idx, this.chats.length - 1)];
          this.activeChatId = next.id;
        }
      }
      this.persistWorkspace();
    },
    chatTurnSummary(chat) {
      if (chat.pending) return 'Генерирует ответ…';
      const n = chat.turns.length;
      if (!n) return 'Новый диалог';
      if (n % 10 === 1 && n % 100 !== 11) return n + ' вопрос';
      if (n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 10 || n % 100 >= 20)) return n + ' вопроса';
      return n + ' вопросов';
    },
    runningStageHint(turn) {
      if (!this.admin || !turn.stages?.length) return 'Ищу релевантные фрагменты и формирую ответ…';
      const running = turn.stages.find(s => s.status === 'running');
      return running ? (running.label || running.id) + '…' : 'Готовлю ответ…';
    },
    async refreshHealth() {
      if (this.healthPending) return;
      this.healthPending = true;
      try {
        const data = await (await request('/api/health')).json();
        this.health = data.lm_studio_ok ? 'ok' : 'offline';
        this.healthDetail = this.admin ? (data.chat_model || data.lm_studio_message || '') : '';
      } catch {
        this.health = 'error';
      } finally {
        this.healthPending = false;
      }
    },
    async refreshAdmin() {
      if (this.monitorPending) return;
      this.monitorPending = true;
      try {
        const data = await (await request('/api/admin/status')).json();
        this.monitor = data;
        this.monitorError = '';
        if (data.summary && !this.restoredForm && !this.indexing) {
          this.restoredForm = true;
          if (!this.path) {
            this.path = data.summary.path;
            this.mode = data.summary.mode;
            this.ocr = data.summary.ocr === true;
          }
        }
      } catch {
        this.monitorError = 'Мониторинг недоступен.';
      } finally {
        this.monitorPending = false;
      }
    },
    async buildIndex() {
      if (this.indexBusy || !this.path.trim()) return;
      this.indexing = true;
      this.restoredForm = true;
      this.indexNotice = '';
      this.indexError = false;
      this.stages = [];
      let finished = false;
      try {
        await readStream('/api/index/stream', { path: this.path.trim(), mode: this.mode, ocr: this.ocr }, (event, data) => {
          if (event === 'stage') {
            recordStage(this.stages, data);
            this.monitor.indexing = true;
          } else if (event === 'done') {
            finished = true;
            this.monitor.summary = data;
            this.stages = data.stages || this.stages;
            this.indexNotice = 'Новый индекс активен.';
          } else if (event === 'error') {
            finished = true;
            this.stages = data.stages || this.stages;
            this.indexNotice = data.detail;
            this.indexError = !data.cancelled;
          }
        });
        if (!finished) throw new Error('Поток индексации завершился без результата.');
      } catch (error) {
        this.indexNotice = error.message;
        this.indexError = true;
      } finally {
        this.indexing = false;
        if (finished) {
          this.monitor.indexing = false;
          this.monitor.stopping = false;
        }
        this.refreshAdmin();
        this.refreshHealth();
      }
    },
    async stopIndex() {
      if (!this.monitor.indexing || this.stopPending || this.monitor.stopping) return;
      this.stopPending = true;
      try {
        const data = await (await request('/api/index/stop', {})).json();
        if (data.stopping && this.monitor.indexing) this.monitor.stopping = true;
        if (!data.stopping) this.refreshAdmin();
      } catch (error) {
        this.monitorError = 'Не удалось остановить индексацию. ' + error.message;
      } finally {
        this.stopPending = false;
      }
    },
    resizeDraft() {
      const input = this.$refs.input;
      if (!input) return;
      input.style.height = 'auto';
      input.style.height = input.scrollHeight + 'px';
    },
    onDraftInput() {
      this.resizeDraft();
      this.schedulePersist();
    },
    updateFollow() {
      const log = this.$refs.log;
      if (!log) return;
      this.follow = log.scrollHeight - log.clientHeight - log.scrollTop < 90;
    },
    jumpToLatest() {
      const log = this.$refs.log;
      if (!log) return;
      this.follow = true;
      log.scrollTop = log.scrollHeight;
    },
    scrollAfterRender(chatId) {
      if (chatId && chatId !== this.activeChatId) return;
      this.$nextTick(() => {
        if (this.follow) this.jumpToLatest();
      });
    },
    handleEnter(event) {
      if (event.shiftKey || event.isComposing || this.composing || event.keyCode === 229) return;
      event.preventDefault();
      if (!event.repeat) this.submit();
    },
    submit() {
      const chat = this.activeChat;
      if (!chat) return;
      const question = (chat.draft || '').trim();
      if (!question || chat.pending || this.composing) return;
      chat.draft = '';
      if (!chat.turns.length || chat.title === 'Новый чат') {
        chat.title = buildChatTitle(question);
      }
      chat.updatedAt = Date.now();
      this.$nextTick(this.resizeDraft);
      this.$refs.input?.focus({ preventScroll: true });
      this.follow = true;
      const turn = Vue.reactive({ id: makeUid('turn'), question });
      chat.turns.push(turn);
      this.persistWorkspace();
      this.ask(turn, chat);
    },
    stopGeneration(chat) {
      const target = chat || this.activeChat;
      if (!target) return;
      const ctrl = chatAbortControllers.get(target.id);
      if (ctrl) {
        ctrl.abort();
        chatAbortControllers.delete(target.id);
      }
    },
    async ask(turn, targetChat) {
      const chat = targetChat || this.activeChat;
      if (!chat || chat.pending) return;

      const controller = new AbortController();
      chatAbortControllers.set(chat.id, controller);

      Object.assign(turn, {
        pending: true,
        stopped: false,
        answer: '',
        error: '',
        model: '',
        sources: [],
        stages: [],
        elapsed: null,
      });
      chat.pending = true;
      chat.updatedAt = Date.now();
      this.scrollAfterRender(chat.id);
      let received = false;

      try {
        const payload = { question: turn.question };
        if (admin) payload.mode = this.mode;
        await readStream('/api/ask/stream', payload, (event, data) => {
          if (event === 'token' && typeof data.text === 'string') turn.answer += data.text;
          if (event === 'stage' && admin) recordStage(turn.stages, data);
          if (event === 'sources' && Array.isArray(data.sources)) turn.sources = data.sources;
          if (event === 'done' && typeof data.answer === 'string') {
            received = true;
            turn.answer = data.answer;
            turn.model = data.model || '';
            turn.sources = data.sources || turn.sources;
            turn.stages = data.stages || turn.stages;
            turn.elapsed = data.total_ms ?? null;
          }
          if (event === 'error') {
            turn.error = data.detail || 'Не удалось получить ответ.';
            turn.answer = data.partial_answer || turn.answer;
            turn.stages = data.stages || turn.stages;
            turn.elapsed = data.elapsed_ms ?? null;
          }
          this.scrollAfterRender(chat.id);
        }, controller.signal);
        if (!received && !turn.error && !controller.signal.aborted) {
          throw new Error('Поток ответа прервался.');
        }
      } catch (error) {
        if (error && error.name === 'AbortError') {
          turn.stopped = true;
        } else {
          turn.error = error.message;
        }
      } finally {
        if (chatAbortControllers.get(chat.id) === controller) {
          chatAbortControllers.delete(chat.id);
        }
        turn.pending = false;
        chat.pending = false;
        chat.updatedAt = Date.now();
        this.persistWorkspace();
        this.scrollAfterRender(chat.id);
        if (turn.error || this.health !== 'ok') this.refreshHealth();
      }
    },
    async copy(turn) {
      try {
        await navigator.clipboard.writeText(turn.answer);
        this.copied = turn.id;
        this.copyError = '';
        window.setTimeout(() => {
          if (this.copied === turn.id) this.copied = '';
        }, 1800);
      } catch {
        this.copyError = 'Не удалось скопировать ответ.';
      }
    },
  },
  template: `
    <div class="app-shell" :class="{ 'sidebar-collapsed': !sidebarOpen }">
      <div v-if="sidebarOpen" class="mobile-backdrop" @click="closeMobileSidebar" aria-hidden="true"></div>

      <aside class="sidebar" :aria-hidden="!sidebarOpen" :aria-label="admin ? 'Боковая панель управления' : 'Список чатов'">
        <div class="sidebar-top">
          <div class="brand">
            <img v-if="favicon" class="brand-badge" :src="favicon" alt="">
            <div class="brand-text">
              <strong>PDFR</strong>
              <span v-if="admin" class="admin-tag">Админ</span>
            </div>
          </div>
          <button type="button" class="icon-btn" @click="toggleSidebar" title="Скрыть панель" aria-label="Скрыть боковую панель">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" stroke-width="1.8"/>
              <path d="M9 4v16" stroke="currentColor" stroke-width="1.8"/>
            </svg>
          </button>
        </div>

        <div v-if="admin" class="sidebar-tabs" role="tablist" aria-label="Разделы управления">
          <button type="button" role="tab" :aria-selected="sidebarTab === 'chats'"
                  class="tab-btn" :class="{ active: sidebarTab === 'chats' }" @click="sidebarTab = 'chats'">
            Чаты <span class="tab-count">{{ chats.length }}/{{ maxChats }}</span>
          </button>
          <button type="button" role="tab" :aria-selected="sidebarTab === 'index'"
                  class="tab-btn" :class="{ active: sidebarTab === 'index' }" @click="sidebarTab = 'index'">
            Индекс
            <span v-if="indexBusy" class="pulse-dot" aria-hidden="true"></span>
          </button>
          <button type="button" role="tab" :aria-selected="sidebarTab === 'monitor'"
                  class="tab-btn" :class="{ active: sidebarTab === 'monitor' }" @click="sidebarTab = 'monitor'">
            Монитор
            <span v-if="usageStats.active_answers" class="pulse-dot" aria-hidden="true"></span>
            <span v-else class="tab-count">{{ usageStats.online_users }}</span>
          </button>
        </div>

        <div v-show="!admin || sidebarTab === 'chats'" class="sidebar-chats">
          <button type="button" class="new-chat-btn" @click="createNewChat" :disabled="!canCreateChat"
                  :title="canCreateChat ? 'Создать новый чат' : 'Достигнут лимит: максимум 3 чата'">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
            </svg>
            <span>Новый чат</span>
            <span class="quota-pill">{{ chats.length }}/{{ maxChats }}</span>
          </button>

          <div class="quota-meter" aria-hidden="true">
            <span v-for="slot in maxChats" :key="slot" class="quota-slot" :class="{ filled: slot <= chats.length }"></span>
          </div>
          <p v-if="!canCreateChat" class="quota-hint">Лимит: 3 чата. Удалите один, чтобы открыть новый.</p>

          <div class="chat-section-label">Ваши чаты</div>
          <nav class="chat-list" aria-label="Чаты">
            <div v-for="chat in chats" :key="chat.id" class="chat-item-wrap"
                 :class="{ active: mainView === 'chat' && chat.id === activeChat.id }">
              <button type="button" class="chat-item" @click="selectChat(chat.id)"
                      :aria-current="chat.id === activeChat.id ? 'page' : undefined">
                <span class="chat-item-icon" aria-hidden="true">
                  <span v-if="chat.pending" class="pulse-dot"></span>
                  <svg v-else viewBox="0 0 24 24" fill="none">
                    <path d="M4 6.5A2.5 2.5 0 0 1 6.5 4h11A2.5 2.5 0 0 1 20 6.5v8A2.5 2.5 0 0 1 17.5 17H9l-5 3.5V6.5z"
                          stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
                  </svg>
                </span>
                <span class="chat-item-body">
                  <span class="chat-item-title">{{ chat.title }}</span>
                  <span class="chat-item-meta">{{ chatTurnSummary(chat) }}</span>
                </span>
              </button>
              <button v-if="chats.length > 1 || chat.turns.length > 0" type="button" class="chat-delete-btn"
                      @click.stop="deleteChat(chat.id)"
                      :title="chats.length === 1 ? 'Очистить чат' : 'Удалить чат'"
                      :aria-label="(chats.length === 1 ? 'Очистить чат ' : 'Удалить чат ') + chat.title">
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path d="M6 6l12 12M18 6L6 18" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>
                </svg>
              </button>
            </div>
          </nav>

          <div class="chat-section-label">Инструменты</div>
          <button type="button" class="batch-nav-btn" :class="{ active: mainView === 'batch' }" @click="openBatchView">
            <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" stroke-width="1.8"/>
              <path d="M3 9.5h18M9 9.5V20" stroke="currentColor" stroke-width="1.7"/>
            </svg>
            <span>Пакет (Excel)</span>
            <span v-if="batchRunning" class="pulse-dot" aria-hidden="true"></span>
            <span v-else-if="batchItems.length" class="quota-pill">{{ batchDoneCount }}/{{ batchItems.length }}</span>
          </button>
        </div>

        <div v-if="admin && sidebarTab === 'index'" class="sidebar-index">
          <div class="index-card">
            <div class="index-heading">
              <h2>Состояние индекса</h2>
              <span class="index-badge" :data-active="!!indexSummary">{{ indexSummary ? 'Активен' : 'Не загружен' }}</span>
            </div>
            <p v-if="indexSummary" class="index-path" :title="indexSummary.path">{{ indexSummary.path }}</p>
            <dl v-if="indexSummary" class="index-counts">
              <div><dt>PDF</dt><dd>{{ indexSummary.files_indexed }}/{{ indexSummary.files_total }}</dd></div>
              <div><dt>Страницы</dt><dd>{{ indexSummary.page_count }}</dd></div>
              <div><dt>Фрагменты</dt><dd>{{ indexSummary.chunk_count }}</dd></div>
              <div v-if="indexSummary.ocr"><dt>OCR стр.</dt><dd>{{ indexSummary.ocr_pages }}</dd></div>
            </dl>
          </div>

          <form class="index-form" @submit.prevent="buildIndex">
            <label>Файл или папка
              <input v-model="path" type="text" placeholder="C:\\Документы" autocomplete="off" spellcheck="false" required :readonly="indexBusy">
            </label>
            <label>Режим индекса и поиска
              <select v-model="mode" :disabled="indexBusy">
                <option value="lexical">BM25</option>
                <option value="hybrid">Гибрид</option>
              </select>
            </label>
            <label class="checkbox">
              <input v-model="ocr" type="checkbox" :disabled="indexBusy">
              <span>OCR для сканов</span>
            </label>
            <button class="btn-primary" type="submit" :disabled="indexBusy || !path.trim()">
              {{ indexBusy ? 'Индексация…' : 'Индексировать' }}
            </button>
            <button v-if="indexBusy" class="btn-danger" type="button" @click="stopIndex"
                    :disabled="!monitor.indexing || monitor.stopping || stopPending">
              Остановить индексацию
            </button>
          </form>

          <p v-if="indexCaption" class="index-feedback" :class="{ error: indexError && !indexBusy }" role="status">{{ indexCaption }}</p>
          <stage-list :stages="indexStages" title="Этапы индексации" :expanded="indexBusy"></stage-list>
          <details v-if="indexSummary?.warnings?.length || indexSummary?.pages_without_text?.length" class="disclosure">
            <summary>Предупреждения</summary>
            <ul>
              <li v-for="(warning, i) in indexSummary.warnings" :key="i">{{ warning }}</li>
              <li v-for="(item, i) in indexSummary.pages_without_text" :key="'page-' + i">
                {{ item.filename }} — без текста: {{ item.pages.join(', ') }}
              </li>
            </ul>
          </details>
          <p class="monitor" role="status">{{ monitorError || ('Ответов в работе: ' + (monitor.active_answers ?? '…')) }}</p>
        </div>

        <div v-if="admin && sidebarTab === 'monitor'" class="sidebar-monitor">
          <div class="monitor-head">
            <h2>Онлайн и расход</h2>
            <span class="uptime-badge">Работает {{ formatUptime(usageStats.uptime_seconds) }}</span>
          </div>

          <div class="monitor-grid">
            <div class="stat-tile">
              <span class="stat-label">Онлайн сейчас</span>
              <strong class="stat-value">{{ usageStats.online_users }}</strong>
              <span class="stat-sub">Гостей: {{ usageStats.online_public }} · Лок.: {{ usageStats.online_local }}</span>
            </div>
            <div class="stat-tile">
              <span class="stat-label">В работе</span>
              <strong class="stat-value">{{ usageStats.active_answers }}</strong>
              <span class="stat-sub">Одновременных ответов</span>
            </div>
            <div class="stat-tile">
              <span class="stat-label">Запросов</span>
              <strong class="stat-value">{{ formatInt(usageStats.total_requests) }}</strong>
              <span class="stat-sub">Готово: {{ formatInt(usageStats.completed_requests) }} · Ошибок: {{ formatInt(usageStats.error_requests) }}</span>
            </div>
            <div class="stat-tile">
              <span class="stat-label">Токены</span>
              <strong class="stat-value">{{ formatInt(usageStats.total_tokens) }}</strong>
              <span class="stat-sub">
                Вх: {{ formatInt(usageStats.prompt_tokens) }} · Вых: {{ formatInt(usageStats.completion_tokens) }}
                <template v-if="usageStats.reasoning_tokens"> · Расс.: {{ formatInt(usageStats.reasoning_tokens) }}</template>
              </span>
            </div>
          </div>

          <div class="monitor-subhead">
            <span>Пользователи ({{ usageStats.clients.length }})</span>
          </div>

          <div v-if="!usageStats.clients.length" class="monitor-empty">
            Пока никто не подключался к чату.
          </div>

          <ul v-else class="client-list">
            <li v-for="client in usageStats.clients" :key="client.id" class="client-card" :data-online="client.online">
              <div class="client-top">
                <span class="client-dot" :data-state="client.active_answers ? 'busy' : client.online ? 'online' : 'idle'" aria-hidden="true"></span>
                <span class="channel-pill" :data-channel="client.channel">{{ client.channel === 'public' ? 'Гость' : 'Локально' }}</span>
                <span class="client-state">
                  {{ client.active_answers ? 'Генерирует' : (client.online ? 'Онлайн' : formatIdle(client.idle_seconds)) }}
                </span>
              </div>
              <div class="client-label" :title="client.label">{{ client.label }}</div>
              <div class="client-stats">
                <span>Запросов: {{ formatInt(client.requests) }}</span>
                <span>Токенов: {{ formatInt(client.total_tokens) }}</span>
              </div>
            </li>
          </ul>

          <button type="button" class="btn-secondary" @click="resetUsage" :disabled="resetPending">
            {{ resetPending ? 'Сброс…' : 'Сбросить счётчики' }}
          </button>
          <p v-if="monitorError" class="index-feedback error" role="status">{{ monitorError }}</p>
        </div>

        <div class="sidebar-footer">
          <div v-if="admin" class="sidebar-status-line">
            <span class="health-dot" :data-active="!!indexSummary" aria-hidden="true"></span>
            <span>{{ indexSummary ? 'Индекс' : 'Без индекса' }} · Онлайн: {{ usageStats.online_users }} · Ток.: {{ formatInt(usageStats.total_tokens) }}</span>
          </div>
          <div v-else class="sidebar-status-line">
            <span>До {{ maxChats }} чатов</span>
          </div>
        </div>
      </aside>

      <div class="main-stage">
        <header class="topbar">
          <div class="topbar-left">
            <button type="button" class="icon-btn" @click="toggleSidebar"
                    :title="sidebarOpen ? 'Скрыть панель' : 'Открыть панель'"
                    :aria-label="sidebarOpen ? 'Скрыть панель' : 'Открыть панель'">
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3" y="4" width="18" height="16" rx="3" stroke="currentColor" stroke-width="1.8"/>
                <path d="M9 4v16" stroke="currentColor" stroke-width="1.8"/>
              </svg>
            </button>
            <div class="topbar-title-group">
              <h1 class="topbar-title">{{ mainView === 'batch' ? 'Пакет (Excel)' : activeChat.title }}</h1>
              <span class="topbar-sub">
                {{ mainView === 'batch'
                  ? (batchItems.length ? (batchDoneCount + '/' + batchItems.length + ' готово') : ('до ' + maxBatchQuestions + ' вопросов по очереди'))
                  : (chats.length + '/' + maxChats + ' чатов') }}
              </span>
            </div>
          </div>

          <div class="topbar-right">
            <button v-if="mainView === 'batch'" type="button" class="top-chip-btn" @click="openChatView">
              <span>К чату</span>
            </button>
            <button v-else-if="!sidebarOpen && canCreateChat" type="button" class="top-chip-btn" @click="createNewChat" title="Новый чат">
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>
              </svg>
              <span>Новый чат</span>
            </button>
            <a v-if="admin" class="top-link" href="/">Режим пользователя</a>
            <button type="button" class="health-pill compact" :data-state="health" :title="healthDetail || 'Обновить статус'"
                    @click="refreshHealth" :aria-busy="healthPending">
              <span class="health-dot" aria-hidden="true"></span>
              <span>{{ healthLabel }}</span>
            </button>
          </div>
        </header>

        <section v-if="mainView === 'chat'" class="chat-workspace" :aria-label="admin ? 'Проверка чата' : 'Чат'">
          <div ref="log" class="chat-log" role="log" aria-label="Сообщения" tabindex="0" @scroll="updateFollow">
            <div v-if="!turns.length" class="empty-hero">
              <div class="hero-intro">
                <img v-if="favicon" class="hero-icon" :src="favicon" alt="">
                <h2>{{ admin ? 'Проверка ответов' : 'PDFR' }}</h2>
                <p class="hero-subtitle">
                  {{ admin
                    ? 'Сравнивайте результаты поиска и ответы модели по найденным источникам.'
                    : 'Задайте вопрос по PDF и откройте страницы, на которые опирается ответ.' }}
                </p>
              </div>
            </div>

            <div v-else class="transcript">
              <article v-for="turn in turns" :key="turn.id" class="turn">
                <div class="user-row">
                  <div class="user-bubble">
                    <span class="sr-only">Вы</span>
                    <div class="markdown" v-markdown="turn.question"></div>
                  </div>
                </div>

                <div class="assistant-row">
                  <img v-if="favicon" class="assistant-avatar" :src="favicon" alt="">
                  <div class="assistant-body">
                    <div class="assistant-meta">
                      <span class="assistant-name">PDFR</span>
                      <span v-if="admin && turn.model" class="meta-pill">{{ turn.model }}</span>
                      <span v-if="!turn.pending && formatTime(turn.elapsed) && turn.elapsed > 0" class="meta-pill">{{ formatTime(turn.elapsed) }}</span>
                      <span v-if="turn.stopped" class="meta-pill muted">Остановлено</span>
                    </div>

                    <div v-if="turn.pending && !turn.answer" class="thinking-box" role="status">
                      <span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>
                      <span>{{ runningStageHint(turn) }}</span>
                    </div>
                    <div v-else-if="turn.pending" class="streaming-text">
                      <span>{{ turn.answer }}</span><span class="stream-cursor" aria-hidden="true"></span>
                    </div>
                    <div v-else-if="turn.answer" class="markdown" v-markdown="turn.answer"></div>

                    <div v-if="turn.error" class="answer-error">
                      <p role="status">{{ turn.error }}</p>
                      <button type="button" class="action-chip" @click="ask(turn, activeChat)" :disabled="answering">
                        Повторить
                      </button>
                    </div>

                    <details v-if="turn.sources?.length" class="disclosure sources">
                      <summary>
                        <span>Источники</span>
                        <span class="meta-pill">{{ turn.sources.length }}</span>
                      </summary>
                      <div class="sources-list">
                        <details v-for="(source, i) in turn.sources" :key="i" class="fragment">
                          <summary>
                            <span class="source-id">{{ source.id }}</span>
                            <span class="source-file">{{ source.filename }}</span>
                            <span class="source-page">стр. {{ source.page_number }}</span>
                          </summary>
                          <p>{{ source.text }}</p>
                        </details>
                      </div>
                    </details>

                    <stage-list v-if="admin" :stages="turn.stages" title="Этапы ответа" :elapsed="turn.elapsed"></stage-list>

                    <div v-if="!turn.pending && (turn.answer || turn.stopped)" class="answer-actions">
                      <button v-if="turn.answer" type="button" class="action-btn" @click="copy(turn)">
                        <svg v-if="copied === turn.id" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <path d="M5 13l4 4L19 7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                        <svg v-else viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <rect x="9" y="9" width="11" height="11" rx="2" stroke="currentColor" stroke-width="1.8"/>
                          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" stroke="currentColor" stroke-width="1.8"/>
                        </svg>
                        <span>{{ copied === turn.id ? 'Скопировано' : 'Копировать' }}</span>
                      </button>
                      <button type="button" class="action-btn" @click="ask(turn, activeChat)" :disabled="answering">
                        <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <path d="M4 12a8 8 0 0 1 13.66-5.66L20 8.5M20 4v4.5h-4.5M20 12a8 8 0 0 1-13.66 5.66L4 15.5M4 20v-4.5h4.5"
                                stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                        <span>Повторить</span>
                      </button>
                    </div>
                  </div>
                </div>
              </article>
            </div>
          </div>

          <div class="composer-dock">
            <button v-if="!follow && turns.length" type="button" class="jump-btn" @click="jumpToLatest" aria-label="К последнему сообщению">
              <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path d="M12 5v14M5 12l7 7 7-7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
              </svg>
              <span>К последнему</span>
            </button>

            <form class="composer" @submit.prevent="answering ? stopGeneration(activeChat) : submit()">
              <textarea ref="input" v-model="activeChat.draft" rows="1"
                        placeholder="Задайте вопрос по документам…"
                        aria-label="Вопрос"
                        @input="onDraftInput"
                        @keydown.enter="handleEnter"
                        @compositionstart="composing = true"
                        @compositionend="composing = false"></textarea>

              <div class="composer-toolbar">
                <div class="composer-left">
                  <label v-if="admin" class="mode-switch" title="Режим поиска">
                    <span>Поиск:</span>
                    <select v-model="mode" :disabled="answering">
                      <option value="hybrid">Гибрид</option>
                      <option value="lexical">BM25</option>
                    </select>
                  </label>
                  <span v-else class="composer-hint-inline">
                    Enter — отправить · Shift+Enter — перенос строки
                  </span>
                </div>

                <button v-if="answering" type="button" class="send-btn stop-mode" @click="stopGeneration(activeChat)"
                        aria-label="Остановить генерацию" title="Остановить генерацию">
                  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
                    <rect x="7" y="7" width="10" height="10" rx="2"/>
                  </svg>
                </button>
                <button v-else type="submit" class="send-btn" aria-label="Отправить" title="Отправить (Enter)"
                        :disabled="!activeChat.draft || !activeChat.draft.trim()">
                  <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <path d="M12 19V5M5 12l7-7 7 7" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
                  </svg>
                </button>
              </div>
            </form>

            <p v-if="admin || copyError" class="composer-footer" role="status">
              {{ copyError || 'Enter — отправить · Shift+Enter — новая строка' }}
            </p>
          </div>
        </section>

        <section v-else class="batch-workspace" aria-label="Пакетная обработка вопросов">
          <div class="batch-scroll">
            <div class="batch-container">
              <div class="batch-intro">
                <div>
                  <h2>Пакетный прогон из Excel</h2>
                  <p>
                    Вставьте столбец вопросов из Excel (по одному в строке) или загрузите файл —
                    вопросы будут выполняться строго по очереди (до {{ maxBatchQuestions }} шт. за прогон), без создания лишних чатов.
                  </p>
                </div>
                <label v-if="admin" class="mode-switch" title="Режим поиска">
                  <span>Поиск:</span>
                  <select v-model="mode" :disabled="batchRunning">
                    <option value="hybrid">Гибрид</option>
                    <option value="lexical">BM25</option>
                  </select>
                </label>
              </div>

              <div class="batch-input-card">
                <textarea v-model="batchInput" class="batch-textarea" rows="5"
                          :disabled="batchRunning"
                          placeholder="Скопируйте столбец ячеек в Excel (Ctrl+C) и вставьте сюда (Ctrl+V), по одному вопросу на строке…"></textarea>

                <div class="batch-controls">
                  <label class="btn-secondary file-btn" :class="{ disabled: batchRunning }">
                    <input type="file" :accept="admin ? '.xlsx,.csv,.tsv,.txt' : '.csv,.tsv,.txt'"
                           @change="onBatchFileSelected" :disabled="batchRunning">
                    <span>{{ admin ? 'Загрузить .xlsx / .csv' : 'Загрузить .csv / .txt' }}</span>
                  </label>

                  <span class="batch-count-pill">
                    Найдено строк: {{ parsedBatchQuestions.length }} / {{ maxBatchQuestions }}
                  </span>

                  <div class="batch-actions-right">
                    <button v-if="batchItems.length && !batchRunning" type="button" class="btn-secondary" @click="clearBatch">
                      Очистить
                    </button>
                    <button v-if="batchRunning" type="button" class="btn-danger" @click="stopBatch">
                      Остановить
                    </button>
                    <button v-else-if="batchItems.length && batchPendingCount > 0 && !parsedBatchQuestions.length"
                            type="button" class="btn-primary" @click="resumeBatch">
                      Продолжить ({{ batchPendingCount }})
                    </button>
                    <button v-else type="button" class="btn-primary" @click="startBatch"
                            :disabled="!parsedBatchQuestions.length || parsedBatchQuestions.length > maxBatchQuestions">
                      Запустить по очереди ({{ parsedBatchQuestions.length }})
                    </button>
                  </div>
                </div>

                <p v-if="batchError" class="batch-error" role="status">{{ batchError }}</p>
              </div>

              <div v-if="batchItems.length" class="batch-toolbar">
                <div class="batch-progress-text">
                  <strong>Готово {{ batchDoneCount }} из {{ batchItems.length }}</strong>
                  <span v-if="batchErrorCount"> · Ошибок: {{ batchErrorCount }}</span>
                </div>
                <div v-if="batchHasAnswers" class="batch-export-group">
                  <button type="button" class="btn-secondary" @click="copyBatchTsv">
                    {{ batchCopied === 'tsv' ? 'Скопировано!' : 'Копировать для Excel' }}
                  </button>
                  <button type="button" class="btn-secondary" @click="exportBatchCsv">
                    Скачать .csv
                  </button>
                  <button type="button" class="btn-secondary" @click="exportBatchMd">
                    Скачать .md
                  </button>
                </div>
              </div>

              <div v-if="batchItems.length" class="batch-progress-bar" aria-hidden="true">
                <div class="batch-progress-fill" :style="{ width: Math.round((batchDoneCount / batchItems.length) * 100) + '%' }"></div>
              </div>

              <div v-if="batchItems.length" class="batch-list">
                <article v-for="(item, idx) in batchItems" :key="item.id" class="batch-card" :data-status="item.status">
                  <header class="batch-card-head">
                    <span class="batch-num">#{{ idx + 1 }}</span>
                    <h3 class="batch-question">{{ item.question }}</h3>
                    <span class="batch-status-pill" :data-status="item.status">{{ batchStatusLabel(item) }}</span>
                  </header>

                  <div v-if="item.status === 'running' && !item.answer" class="thinking-box" role="status">
                    <span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span>
                    <span>Поиск и генерация ответа…</span>
                  </div>
                  <div v-else-if="item.status === 'running'" class="streaming-text">
                    <span>{{ item.answer }}</span><span class="stream-cursor" aria-hidden="true"></span>
                  </div>
                  <div v-else-if="item.answer" class="markdown" v-markdown="item.answer"></div>

                  <p v-if="item.error" class="batch-item-error">{{ item.error }}</p>

                  <details v-if="item.sources?.length" class="disclosure sources">
                    <summary>
                      <span>Источники</span>
                      <span class="meta-pill">{{ item.sources.length }}</span>
                    </summary>
                    <div class="sources-list">
                      <details v-for="(source, sIdx) in item.sources" :key="sIdx" class="fragment">
                        <summary>
                          <span class="source-id">{{ source.id }}</span>
                          <span class="source-file">{{ source.filename }}</span>
                          <span class="source-page">стр. {{ source.page_number }}</span>
                        </summary>
                        <p>{{ source.text }}</p>
                      </details>
                    </div>
                  </details>

                  <footer v-if="item.status !== 'running'" class="batch-card-actions">
                    <button v-if="item.answer" type="button" class="action-btn" @click="copyBatchItem(item, false)">
                      <span>{{ batchCopied === item.id ? 'Скопировано' : 'Копировать' }}</span>
                    </button>
                    <button v-if="item.answer && item.sources?.length" type="button" class="action-btn" @click="copyBatchItem(item, true)">
                      <span>{{ batchCopied === (item.id + ':src') ? 'Скопировано' : 'Копировать с источниками' }}</span>
                    </button>
                    <button type="button" class="action-btn" @click="retryBatchItem(item)" :disabled="batchRunning">
                      <span>{{ item.status === 'done' ? 'Повторить' : 'Запустить' }}</span>
                    </button>
                    <button type="button" class="action-btn" @click="removeBatchItem(item.id)" :disabled="batchRunning">
                      <span>Убрать</span>
                    </button>
                  </footer>
                </article>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>`,
}).mount(mount);
