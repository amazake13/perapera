import type { AppSettings, GlossaryData, ModelStatus, OverlayLine, Progress, ServiceState } from '../shared/api'
import { listMicrophones, RunningSource, SourceKind, startMic, startSystem, startWav } from './audio'
import { Block, blocks, Lang, NOTES, other } from './conversation'
import { comboError, FIELDS, getPath, PRESETS } from './settings-fields'
import { PendingDisplay, ServerEvent, Subtitles } from './subtitles'

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T

const TEXT_SIZES = [18, 20, 22, 24, 26, 28, 32, 36, 40, 44]
const DEFAULT_TEXT_SIZE = 26

const subs = new Subtitles()
let socket: WebSocket | null = null
let socketPort: number | null = null
let serverConfig: Record<string, unknown> = {}
let modelReady = false
let source: RunningSource | null = null
let kind: SourceKind = 'mic'
let wavFile: File | null = null
let settings: AppSettings
let glossary: GlossaryData = { terms: [] }
let services: ServiceState = { sidecar: { state: 'starting' }, llama: { state: 'stopped' } }
let modelState: { tone: Tone; text: string } = { tone: 'warn', text: '–' }
let memory = '–'
const settleLatencies: number[] = []
const mtLatencies: number[] = []
const logLines: string[] = []
let e2e: { settled: unknown[]; translations: unknown[]; running: boolean } | null = null

type Tone = '' | 'ok' | 'warn' | 'bad'

// -- WebSocket ------------------------------------------------------------------

function connect(port: number): void {
  if (socketPort === port && socket && socket.readyState <= WebSocket.OPEN) return
  socket?.close()
  socketPort = port
  const ws = new WebSocket(`ws://127.0.0.1:${port}`)
  ws.binaryType = 'arraybuffer'
  socket = ws
  ws.onopen = () => {
    if (glossary.terms.length) ws.send(JSON.stringify({ type: 'glossary', ...glossary }))
  }
  ws.onmessage = (message) => handle(JSON.parse(message.data as string) as ServerEvent)
  ws.onclose = () => {
    if (socket !== ws) return
    socket = null
    if (source) interrupt()
    modelReady = false
    modelState = { tone: 'bad', text: '聞き取りの処理と切れました' }
    updateControls()
    // サイドカーが起き直したら state でポートが届く。同じポートのままなら少し待って繋ぎ直す
    setTimeout(() => socketPort === port && socket === null && connect(port), 1000)
  }
}

function send(data: ArrayBuffer | string): void {
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(data)
}

function handle(event: ServerEvent): void {
  if (e2e && (event.type === 'settled' || event.type === 'translation')) {
    ;(event.type === 'settled' ? e2e.settled : e2e.translations).push(event)
  }
  switch (event.type) {
    case 'pending':
      subs.pending(event)
      scheduleRender()
      break
    case 'settled':
      subs.settled(event)
      scheduleRender()
      break
    case 'translation':
      subs.translation(event)
      scheduleRender()
      break
    case 'metrics':
      if (event.kind === 'phrase' && typeof event.settle_latency === 'number') push(settleLatencies, event.settle_latency)
      if (event.kind === 'translation' && typeof event.speech_to_translation === 'number')
        push(mtLatencies, event.speech_to_translation)
      renderStatus()
      break
    case 'status':
      handleStatus(event)
      break
    case 'config':
      serverConfig = event.config
      dropRejectedOverrides()
      break
  }
}

// サイドカーが受け付けなかった（設定を変えなかった・前の設定に戻した）項目は、保存した設定からも外す。
// 残すと、次の起動でも同じエラーになる
function dropRejectedOverrides(): void {
  if (!settings) return
  const entries = Object.entries(settings.overrides)
  const kept = entries.filter(([key, value]) => JSON.stringify(getPath(serverConfig, key)) === JSON.stringify(value))
  if (kept.length === entries.length) return
  log('app', `サイドカーが受け付けなかった設定を外しました：${entries.filter((e) => !kept.includes(e)).map(([k]) => k).join(', ')}`)
  settings = { ...settings, overrides: Object.fromEntries(kept) }
  void window.jaen.saveSettings(settings, false)
}

function handleStatus(event: { state?: string; message?: string; [key: string]: unknown }): void {
  if (event.state === 'loading') {
    if (source) interrupt()
    modelReady = false
    const asr = event.asr as { ja: string; en: string }
    const q = event.quantization as { haas: string | null; parakeet: string | null } | null
    const line = `読み込み：${event.runtime}、ASR ${asr.ja} / ${asr.en}、言語判定 ${event.lid}` +
      (q ? `、量子化 Haas ${q.haas ?? 'fp32'}・Parakeet ${q.parakeet ?? 'fp32'}` : '') + `、翻訳 ${event.mt ? 'あり' : 'なし'}`
    // 繋いだ直後は、サイドカーが直前の状態（last_status）も送るので、同じ「読み込み中」が2回届くことがある
    if (modelReady || line !== lastLoading) log('app', line)
    lastLoading = line
    modelState = { tone: 'warn', text: `読み込み中（${asr.ja} / ${asr.en}）` }
  } else if (event.state === 'ready') {
    modelReady = true
    modelState = { tone: 'ok', text: '準備完了' }
    memory = `${Number(event.memory_gb).toFixed(1)} GB`
    log('app', `準備完了：${event.load_seconds} 秒、メモリ ${memory}`)
    if (!bannerSticky) hideBanner()
  } else if (event.state === 'error') {
    modelState = { tone: 'bad', text: 'エラー' }
    showBanner(String(event.message))
    if (e2e) void window.jaen.e2eDone({ ...e2e, error: String(event.message) }) // 通しのテストは待ち続けずに失敗で終わる
  } else if (event.state === 'flushed') {
    log('app', flushedLine(event))
    if (!e2e) warnAboutInput(event)
    if (e2e?.running) void window.jaen.e2eDone(e2e)
  } else if (event.message) {
    log('server', String(event.message))
  }
  updateControls()
}

// -- input ------------------------------------------------------------------------

// 文字が出ないときの手がかり：止めたとき（flush）に、サイドカーが受け取った音の様子をログに残す
function flushedLine(event: Record<string, unknown>): string {
  const db = (v: unknown) => (typeof v === 'number' ? `${v} dBFS` : '無音')
  return (
    `区切り：入力 ${event.input_seconds ?? '?'} 秒、音量 最大 ${db(event.input_peak_dbfs)}・平均 ${db(event.input_rms_dbfs)}、` +
    `声の区間 ${event.phrases ?? '?'}、確定 ${event.settled ?? '?'}（途中の表示を間引いた回数 ${event.dropped_pending}）`
  )
}

let lastLoading = ''

const QUIET_DBFS = -50 // これより小さい音しか来ないなら、音が届いていない（ふつうの声は最大 -30〜-6 dBFS ほど）

// OS のマイクの許可（systemPreferences.getMediaAccessStatus）。Windows の denied / restricted は、Electron が
// DeviceAccessInformation の DeniedByUser / DeniedBySystem を写したもの（electron_api_system_preferences_win.cc）。
// デスクトップアプリで本当に録れないかまでは確かめていないので、止めずに、音が来ないときの案内にだけ使う
let micAccess = 'unknown'

function noSoundAdvice(): string {
  if (kind === 'mic' && (micAccess === 'denied' || micAccess === 'restricted')) {
    return window.jaen.platform === 'win32'
      ? 'Windows でマイクが許可されていません。設定 → プライバシーとセキュリティ → マイク で「マイクへのアクセス」と「デスクトップ アプリがマイクにアクセスできるようにする」をオンにしてください'
      : 'マイクが許可されていません。システム設定 → プライバシーとセキュリティ → マイク で許可してください'
  }
  if (kind === 'mic') return '入力のマイクの選び方と、OS のマイクの許可（Windows：設定 → プライバシーとセキュリティ → マイク）を確かめてください'
  return kind === 'system' ? 'パソコンで音が鳴っているかを確かめてください' : 'WAV に声が入っているかを確かめてください'
}

function warnAboutInput(event: Record<string, unknown>): void {
  const seconds = Number(event.input_seconds ?? 0)
  const peak = typeof event.input_peak_dbfs === 'number' ? event.input_peak_dbfs : null
  if (seconds < 2 || Number(event.settled ?? 0) > 0) return
  if (peak === null || peak < QUIET_DBFS) {
    showBanner(`音がほとんど届いていませんでした（${seconds} 秒、最大 ${peak ?? '無音'}${peak === null ? '' : ' dBFS'}）。${noSoundAdvice()}`)
  } else if (event.phrases === 0) {
    showBanner('音は届いていましたが、声として拾えませんでした。マイクに近づくか、入力の音量を上げてみてください')
  }
}

// 聞いている間に音がずっと来ないときも知らせる（止めるまで待たせない）。黙っているだけで出ないよう、
// ほぼデジタルの無音（部屋の雑音よりずっと小さい）が続いたときだけ
const DEAD_DBFS = -70
const DEAD_MS = 8000
let lastSound = 0
let quietTimer: number | null = null

function watchQuiet(): void {
  const startedAt = performance.now()
  lastSound = 0
  if (quietTimer !== null) clearInterval(quietTimer)
  quietTimer = window.setInterval(() => {
    if (!source) {
      clearInterval(quietTimer!)
      quietTimer = null
      return
    }
    const now = performance.now()
    if (now - startedAt > DEAD_MS && now - Math.max(lastSound, startedAt) > DEAD_MS && !e2e) {
      showBanner(`音が届いていません。${noSoundAdvice()}`)
      lastSound = now // 次に知らせるのは、また DEAD_MS たってから
    }
  }, 1000)
}

async function start(): Promise<void> {
  const handlers = {
    onFrame: (pcm: ArrayBuffer) => send(pcm),
    // 声の大きさで、開始ボタンの点がふくらむ
    onLevel: (rms: number) => {
      if (rms > 10 ** (DEAD_DBFS / 20)) lastSound = performance.now()
      $('level').style.setProperty('--level', String(0.7 + Math.min(1, Math.sqrt(rms) * 2.5)))
    },
    onEnded: (reason: string | null) => {
      stop(reason === null)
      if (reason) showBanner(reason)
    },
  }
  try {
    if (kind === 'mic') {
      if (!(await window.jaen.askMicrophone())) throw new Error('マイクの使用が許可されていません（システム設定のプライバシーで許可してください）')
      micAccess = (await window.jaen.mediaStatus()).microphone
      log('app', `マイクの許可（OS）：${micAccess}`)
      source = await startMic(micDevice ?? undefined, handlers)
    } else if (kind === 'system') {
      source = await startSystem(handlers)
    } else {
      if (!wavFile) throw new Error('WAV ファイルを選んでください')
      source = await startWav(wavFile, handlers)
    }
    hideBanner()
    watchQuiet()
  } catch (e) {
    source = null
    showBanner(`音を聞き取れません：${e instanceof Error ? e.message : e}`)
    log('app', `入力を開けません：${e instanceof Error ? e.message : e}`)
  }
  updateControls()
}

let micDevice: string | null = null

function selectKind(next: SourceKind): void {
  kind = next
  updateControls()
}

function selectWav(file: File | null): void {
  wavFile = file
  if (file) kind = 'wav'
  void refreshInputs()
  updateControls()
}

async function runE2e(): Promise<void> {
  const file = await window.jaen.e2eGet()
  if (!file) return
  e2e = { settled: [], translations: [], running: false }
  // モデルの準備ができたら WAV を流す。流し終わると stop → flush、flushed で書き出して終わる
  // mic / system：入力を開いてから、WAV（前後に無音を足したもの）の長さだけ待って止める
  // 必須のモデルがない（初めて起動したとき）：開いたモデルの画面で「まとめてダウンロード」を押す（人と同じ流れ）
  let downloadClicked = false
  const timer = setInterval(() => {
    const download = $<HTMLButtonElement>('models-required-download')
    if (services.sidecar.state === 'waiting' && !downloadClicked && !$('models-required').hidden && !download.disabled) {
      downloadClicked = true
      log('app', 'e2e: 必須のモデルをまとめてダウンロード')
      download.click()
    }
    if (!modelReady || !socket || socket.readyState !== WebSocket.OPEN) return
    clearInterval(timer)
    selectKind(file.source)
    if (file.bytes) selectWav(new File([new Uint8Array(file.bytes)], file.name))
    e2e!.running = true
    void window.jaen.setOverlay(true)
    void start().then(async () => {
      if (file.source === 'wav') return
      if (!source) return void window.jaen.e2eDone({ ...e2e!, error: '入力を開けませんでした' })
      await window.jaen.e2eStarted()
      setTimeout(() => source && stop(), (file.seconds + 0.5) * 1000)
    })
  }, 200)
}

// 聞いている途中で、モデルの読み込み直し（設定の変更など）が始まったとき。読み込みの間の音は聞き取れないので止める
function interrupt(): void {
  stop(false)
  showBanner('モデルを読み込み直すので、聞き取りを止めました。準備ができたら、もう一度「開始」を押してください', true)
}

function stop(flush = true): void {
  source?.stop()
  source = null
  $('level').style.removeProperty('--level')
  // 入力の終わり：残りを確定して訳す
  if (flush) send(JSON.stringify({ type: 'flush' }))
  updateControls()
}

function updateControls(): void {
  const button = $<HTMLButtonElement>('start')
  button.classList.toggle('on', source !== null)
  $('start-label').textContent = source ? '停止' : '開始'
  button.disabled = !source && (!modelReady || (kind === 'wav' && !wavFile))
  $<HTMLSelectElement>('input').disabled = source !== null
  renderStatus()
  scheduleRender()
}

// 機器の名前から、Chromium が付ける「Default - 」や「(Built-in)」などを外す
function micName(label: string): string {
  return label.replace(/^(Default|Communications|既定|通信) - /, '').replace(/\s*\([^)]*\)$/, '')
}

// 聞き取る音：マイク（機器ごと）、パソコンの音、WAV ファイル を1つの選択肢にまとめる
async function refreshInputs(): Promise<void> {
  const select = $<HTMLSelectElement>('input')
  const devices = await listMicrophones()
  if (micDevice && !devices.some((d) => d.deviceId === micDevice)) micDevice = null
  const mics = devices.map((d, i) => new Option(`マイク：${micName(d.label) || `マイク ${i + 1}`}`, `mic:${d.deviceId}`))
  if (!mics.length) mics.push(new Option('マイク', 'mic:'))
  const options = [
    ...mics,
    new Option('パソコンの音（会議・動画）', 'system'),
    ...(wavFile ? [new Option(`WAV：${wavFile.name}`, 'wav')] : []),
    new Option('WAV ファイルを選ぶ…', 'wav-pick'),
  ]
  select.replaceChildren(...options)
  select.value = kind === 'mic' ? `mic:${micDevice ?? devices[0]?.deviceId ?? ''}` : kind
}

function onInputChange(): void {
  const value = $<HTMLSelectElement>('input').value
  if (value === 'wav-pick') {
    void refreshInputs() // 選び直すまでは前の選択に戻しておく
    $<HTMLInputElement>('wav').click()
    return
  }
  if (value.startsWith('mic:')) {
    micDevice = value.slice(4) || null
    selectKind('mic')
  } else {
    selectKind(value as SourceKind)
  }
}

// -- rendering ----------------------------------------------------------------------

let renderQueued = false
function scheduleRender(): void {
  if (renderQueued) return
  renderQueued = true
  requestAnimationFrame(() => {
    renderQueued = false
    render()
  })
}

function translating(): boolean {
  return settings?.translate !== false && services.llama.state !== 'failed' && services.llama.state !== 'stopped'
}

// IBM Plex Sans JP の「…」は和文の点（字の真ん中の高さ）なので、英語では三つのピリオドにする
const ELLIPSIS = { ja: '…', en: '...' }

function cell(lang: Lang): HTMLElement {
  const element = document.createElement('div')
  element.className = `cell ${lang}`
  element.lang = lang
  return element
}

function note(element: HTMLElement, text: string): void {
  const span = document.createElement('span')
  span.className = 'note'
  span.textContent = text
  element.append(span)
}

function exchangeElement(block: Block, turn: boolean): HTMLElement {
  const element = document.createElement('article')
  element.className = `exchange from-${block.lang ?? 'unknown'}${block.live ? ' live' : ''}${turn ? ' turn' : ''}`
  const cells = { ja: cell('ja'), en: cell('en') }
  if (block.lang) {
    const said = cells[block.lang]
    const heard = cells[other(block.lang)]
    said.classList.add('said')
    said.append(block.text)
    if (block.tail || block.more) {
      const tail = document.createElement('span')
      tail.className = 'tail'
      tail.textContent = block.tail + (block.more ? ELLIPSIS[block.lang] : '')
      said.append(tail)
    }
    heard.classList.add('heard')
    const to = other(block.lang)
    if (block.translation) heard.textContent = block.translation
    else if (block.live) note(heard, NOTES.speaking[to])
    else if (translating()) note(heard, NOTES.translating[to])
    // 点から訳の側へ線をのばす：話した人の列が左なら右へ
    const saidOnLeft = (block.lang === 'ja') !== Boolean(settings?.swapLanes)
    element.dataset.flow = saidOnLeft ? 'right' : 'left'
  } else {
    note(cells.ja, NOTES.listening.ja)
    note(cells.en, NOTES.listening.en)
  }
  const mark = document.createElement('div')
  mark.className = 'mark'
  mark.append(document.createElement('i'))
  element.append(cells.ja, mark, cells.en)
  return element
}

function introElement(): HTMLElement[] {
  const element = document.createElement('div')
  element.className = 'exchange intro'
  const ja = cell('ja')
  const en = cell('en')
  const title = (text: string) => {
    const span = document.createElement('span')
    span.className = 'intro-title'
    span.textContent = text
    return span
  }
  ja.append(title('日本語'), 'あなたが日本語で話した言葉と、英語で話された言葉の日本語訳が、この列に出ます。')
  en.append(title('English'), 'What you say in English, and English translations of what is said in Japanese, appear in this column.')
  const mark = document.createElement('div')
  mark.className = 'mark'
  element.append(ja, mark, en)
  const hint = document.createElement('p')
  hint.className = 'intro-hint'
  hint.textContent =
    services.sidecar.state === 'waiting'
      ? 'はじめに、右上の「…」→「モデル」で必須のモデルをダウンロードしてください'
      : modelReady
        ? '左上の「開始」を押すと、聞き取りを始めます'
        : 'モデルを読み込んでいます。終わると「開始」を押せます'
  return [element, hint]
}

function render(): void {
  const conversation = $('conversation')
  const container = $('turns')
  const atBottom = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 60
  const list = blocks(subs.rows, (row) => subs.display(row), translating())
  conversation.classList.toggle('swapped', Boolean(settings?.swapLanes))
  conversation.classList.toggle('empty', list.length === 0)
  if (list.length === 0) container.replaceChildren(...introElement())
  else container.replaceChildren(...list.map((block, i) => exchangeElement(block, i > 0 && block.lang !== list[i - 1].lang)))
  if (atBottom) conversation.scrollTop = conversation.scrollHeight
  const lines: OverlayLine[] = list.slice(-2).map((b) => ({
    lang: b.lang,
    text: b.text + b.tail + (b.more && b.lang ? ELLIPSIS[b.lang] : ''),
    pending: b.live,
    translation: b.translation ?? undefined,
  }))
  window.jaen.sendOverlay(lines)
}

function push(values: number[], value: number): void {
  values.push(value)
  if (values.length > 10) values.shift()
}

function median(values: number[]): number | null {
  if (!values.length) return null
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor(sorted.length / 2)]
}

function seconds(values: number[]): string {
  const value = median(values)
  return value === null ? '–' : `${value.toFixed(1)} 秒`
}

const SIDECAR_TEXT: Record<string, [string, Tone]> = {
  starting: ['起動中', 'warn'], running: ['起動中', 'warn'], listening: ['動いています', 'ok'],
  restarting: ['起動し直しています', 'bad'], stopped: ['止まっています', 'bad'], failed: ['起動できません', 'bad'],
  waiting: ['モデルを待っています', 'warn'],
}
const LLAMA_TEXT: Record<string, [string, Tone]> = {
  starting: ['起動中', 'warn'], running: ['読み込み中', 'warn'], ready: ['動いています', 'ok'],
  restarting: ['起動し直しています', 'bad'], stopped: ['使わない', ''], failed: ['起動できません', 'bad'],
}

// 上の帯には、いちばん大事な状態を1つだけ出す。詳しくは押すと開く
function renderStatus(): void {
  const [sidecarText, sidecarTone] = SIDECAR_TEXT[services.sidecar.state] ?? [services.sidecar.state, 'warn']
  const [llamaText, llamaTone] = LLAMA_TEXT[services.llama.state] ?? [services.llama.state, 'warn']
  $('status-sidecar').textContent = sidecarText
  $('status-llama').textContent = settings?.translate === false ? '訳さない' : llamaText
  $('status-model').textContent = modelState.text
  $('status-memory').textContent = memory
  $('lat-settle').textContent = seconds(settleLatencies)
  $('lat-mt').textContent = seconds(mtLatencies)
  let summary: [string, Tone]
  if (services.sidecar.state === 'waiting') summary = ['モデルをダウンロードしてください', 'warn']
  else if (sidecarTone === 'bad') summary = [`聞き取りの処理が${sidecarText}`, 'bad']
  else if (modelState.tone === 'bad') summary = [modelState.text, 'bad']
  else if (settings?.translate !== false && llamaTone === 'bad') summary = [`翻訳が${llamaText}`, 'bad']
  else if (!modelReady) summary = ['準備しています', 'warn']
  else if (source) summary = ['聞いています', 'ok']
  else summary = ['準備できました', 'ok']
  $('status-text').textContent = summary[0]
  $('status').dataset.tone = summary[1]
}

// sticky：モデルの準備ができても消さない（もう一度「開始」を押してほしいときなど）
let bannerSticky = false

function showBanner(text: string, sticky = false): void {
  $('banner-text').textContent = text
  $('banner').hidden = false
  bannerSticky = sticky
}

function hideBanner(): void {
  $('banner').hidden = true
  bannerSticky = false
}

function renderServices(state: ServiceState): void {
  // 必須のモデルが足りなくて待ちに入ったら、モデルの画面を開く（初めて起動したときなど）
  const nowWaiting = state.sidecar.state === 'waiting' && services.sidecar.state !== 'waiting'
  services = state
  if (nowWaiting) openModels()
  if (state.sidecar.detail) log('app', state.sidecar.detail)
  if (state.llama.detail) log('app', state.llama.detail)
  if (state.sidecar.state === 'listening' && state.sidecar.port) connect(state.sidecar.port)
  renderStatus()
  scheduleRender()
}

function log(source: string, line: string): void {
  if (e2e) console.log(`[${source}] ${line}`)
  logLines.push(`[${source}] ${line}`)
  if (logLines.length > 500) logLines.shift()
}

// -- view options -------------------------------------------------------------------

function applyView(): void {
  document.documentElement.style.setProperty('--text', `${settings.textSize ?? DEFAULT_TEXT_SIZE}px`)
  const i = TEXT_SIZES.indexOf(settings.textSize ?? DEFAULT_TEXT_SIZE)
  $<HTMLButtonElement>('text-smaller').disabled = i === 0
  $<HTMLButtonElement>('text-larger').disabled = i === TEXT_SIZES.length - 1
  scheduleRender()
}

function changeTextSize(step: number): void {
  const current = settings.textSize ?? DEFAULT_TEXT_SIZE
  const i = TEXT_SIZES.findIndex((size) => size >= current)
  const next = TEXT_SIZES[Math.max(0, Math.min(TEXT_SIZES.length - 1, (i < 0 ? TEXT_SIZES.length - 1 : i) + step))]
  settings = { ...settings, textSize: next }
  void window.jaen.saveSettings(settings, false)
  applyView()
}

function swapLanes(): void {
  settings = { ...settings, swapLanes: !settings.swapLanes }
  void window.jaen.saveSettings(settings, false)
  applyView()
}

// -- settings ------------------------------------------------------------------------

function fieldValue(raw: string): unknown {
  if (raw === 'null') return null
  if (raw !== '' && !Number.isNaN(Number(raw))) return Number(raw)
  return raw
}

function fieldInputs(): HTMLInputElement[] {
  return [...$('fields').querySelectorAll<HTMLInputElement>('[data-key]')]
}

function fieldGet(key: string): unknown {
  const input = fieldInputs().find((i) => i.dataset.key === key)
  return input ? fieldValue(input.value) : getPath(serverConfig, key)
}

// 動かない組み合わせなら理由を出し、適用できないようにする
function validateFields(): void {
  const error = comboError(fieldGet)
  $('combo-error').textContent = error ?? ''
  $<HTMLButtonElement>('settings-apply').disabled = error !== null
  const preset = PRESETS.findIndex((p) => Object.entries(p.values).every(([key, value]) => fieldGet(key) === value))
  $('presets').querySelectorAll<HTMLInputElement>('input').forEach((input) => (input.checked = Number(input.value) === preset))
}

function presetElements(): HTMLLabelElement[] {
  return PRESETS.map((preset, i) => {
    const label = document.createElement('label')
    label.className = 'choice'
    const input = document.createElement('input')
    input.type = 'radio'
    input.name = 'preset'
    input.value = String(i)
    input.addEventListener('change', () => {
      for (const field of fieldInputs()) {
        const value = preset.values[field.dataset.key!]
        if (value === undefined) continue
        field.value = value
        field.dispatchEvent(new Event('change'))
      }
    })
    const title = document.createElement('b')
    title.textContent = preset.label
    const detail = document.createElement('small')
    detail.textContent = preset.detail
    label.append(input, title, detail)
    return label
  })
}

function openSettings(): void {
  $('presets').replaceChildren(...presetElements())
  $('fields').replaceChildren(
    ...FIELDS.map((field) => {
      const label = document.createElement('label')
      label.textContent = field.label
      const current = getPath(serverConfig, field.key)
      let input: HTMLInputElement | HTMLSelectElement
      if (field.options) {
        input = document.createElement('select')
        for (const option of field.options) {
          input.add(new Option(option === null ? 'なし' : String(option), String(option), false, option === current))
        }
      } else {
        input = document.createElement('input')
        input.type = 'number'
        input.step = String(field.step ?? 'any')
        input.value = current === undefined || current === null ? '' : String(current)
      }
      input.dataset.key = field.key
      input.dataset.initial = String(current)
      input.addEventListener('change', () => {
        label.classList.toggle('changed', input.value !== input.dataset.initial)
        validateFields()
      })
      label.append(input)
      return label
    }),
  )
  validateFields()
  $<HTMLInputElement>('opt-translate').checked = settings.translate
  $<HTMLInputElement>('opt-args').value = settings.serverArgs.join(' ')
  $<HTMLInputElement>('opt-opacity').value = String(settings.overlay.opacity)
  $<HTMLInputElement>('opt-font').value = String(settings.overlay.fontSize)
  $<HTMLSelectElement>('opt-pending').value = settings.pendingDisplay ?? 'stable'
  $<HTMLDialogElement>('settings').showModal()
}

async function applySettings(): Promise<void> {
  const changes: Record<string, unknown> = {}
  $('fields')
    .querySelectorAll<HTMLInputElement | HTMLSelectElement>('[data-key]')
    .forEach((input) => {
      if (input.value !== input.dataset.initial) changes[input.dataset.key!] = fieldValue(input.value)
    })
  const next: AppSettings = {
    ...settings,
    overrides: { ...settings.overrides, ...changes },
    translate: $<HTMLInputElement>('opt-translate').checked,
    serverArgs: $<HTMLInputElement>('opt-args').value.split(/\s+/).filter(Boolean),
    overlay: { opacity: Number($<HTMLInputElement>('opt-opacity').value), fontSize: Number($<HTMLInputElement>('opt-font').value) },
    pendingDisplay: $<HTMLSelectElement>('opt-pending').value as PendingDisplay,
  }
  subs.mode = next.pendingDisplay!
  // 翻訳の動かし方を変えたら、llama-server を起動するかどうかから決め直す（メインプロセスが起動し直す）
  const mtChanged = Object.keys(changes).some((key) => key === 'mt.engine' || key.startsWith('mt.onnx.'))
  const restart = next.translate !== settings.translate || next.serverArgs.join(' ') !== settings.serverArgs.join(' ') || mtChanged
  settings = next
  scheduleRender()
  if (!restart && Object.keys(changes).length) send(JSON.stringify({ type: 'config', set: changes }))
  await window.jaen.saveSettings(settings, mtChanged)
}

// -- glossary ------------------------------------------------------------------------

function termRow(term: { ja: string; reading?: string[]; en?: string }): HTMLTableRowElement {
  const tr = document.createElement('tr')
  const cell = (value: string, name: string, label: string) => {
    const td = document.createElement('td')
    const input = document.createElement('input')
    input.value = value
    input.name = name
    input.setAttribute('aria-label', label)
    td.append(input)
    return td
  }
  const remove = document.createElement('button')
  remove.type = 'button'
  remove.className = 'remove'
  remove.setAttribute('aria-label', 'この行を消す')
  remove.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m6 6 8 8m0-8-8 8" /></svg>'
  remove.onclick = () => tr.remove()
  const td = document.createElement('td')
  td.append(remove)
  tr.append(cell(term.ja, 'ja', '日本語'), cell((term.reading ?? []).join(', '), 'reading', '読み'), cell(term.en ?? '', 'en', 'English'), td)
  return tr
}

function openGlossary(): void {
  $('terms').replaceChildren(...glossary.terms.map(termRow))
  if (!glossary.terms.length) $('terms').append(termRow({ ja: '' }))
  $<HTMLDialogElement>('glossary').showModal()
}

async function saveGlossary(): Promise<void> {
  const terms = [...$('terms').querySelectorAll('tr')]
    .map((tr) => {
      const value = (name: string) => (tr.querySelector(`input[name=${name}]`) as HTMLInputElement).value.trim()
      const reading = value('reading').split(/[,、]/).map((s) => s.trim()).filter(Boolean)
      return { ja: value('ja'), en: value('en') || undefined, reading: reading.length ? reading : undefined }
    })
    .filter((t) => t.ja)
  glossary = { ...glossary, terms }
  await window.jaen.saveGlossary(glossary)
  send(JSON.stringify({ type: 'glossary', ...glossary }))
}

// -- models --------------------------------------------------------------------------

const progress = new Map<string, Progress>()

function megabytes(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`
}

function span(className: string, text: string): HTMLSpanElement {
  const element = document.createElement('span')
  element.className = className
  element.textContent = text
  return element
}

function modelElement(model: ModelStatus): HTMLElement {
  const element = document.createElement('div')
  element.className = 'model'
  const name = document.createElement('div')
  name.className = 'model-name'
  name.textContent = model.label
  if (!model.required) name.append(Object.assign(document.createElement('small'), { textContent: '任意' }))
  const meta = document.createElement('div')
  meta.className = 'model-meta'
  const license = document.createElement('a')
  license.href = model.license_url
  license.target = '_blank'
  license.textContent = `ライセンス ${model.license}`
  meta.append(span('', model.use), span('', megabytes(model.total)), license)
  const actions = document.createElement('div')
  actions.className = 'model-actions'
  const p = progress.get(model.id)
  if (p && !p.done && !p.error) {
    const bar = document.createElement('progress')
    bar.max = p.total || 1
    bar.value = p.received
    const cancel = document.createElement('button')
    cancel.type = 'button'
    cancel.textContent = '中止'
    cancel.onclick = () => void window.jaen.cancelModel(model.id)
    actions.append(bar, span('model-state', `${megabytes(p.received)} / ${megabytes(p.total)}`), cancel)
  } else {
    actions.append(
      span(`model-state ${model.ready ? 'ok' : p?.error ? 'bad' : ''}`,
        model.ready ? '用意できています' : p?.error ? p.error : `あと ${megabytes(model.total - model.present)}`),
    )
    if (!model.ready) {
      const button = document.createElement('button')
      button.type = 'button'
      button.className = 'primary'
      button.textContent = model.canDownload ? 'ダウンロード' : 'フォルダから取り込む'
      button.onclick = () => {
        progress.set(model.id, { id: model.id, file: '', received: model.present, total: model.total })
        void (model.canDownload ? window.jaen.downloadModel(model.id) : window.jaen.importModel(model.id))
        void renderModels()
      }
      actions.append(button)
    }
  }
  element.append(name, actions, meta)
  if (model.import_note && !model.ready) element.append(span('model-note', model.import_note))
  return element
}

async function renderModels(): Promise<void> {
  const { dir, models } = await window.jaen.listModels()
  $('models-dir').textContent = dir
  $('model-list').replaceChildren(...models.map(modelElement))
  const missing = models.filter((m) => m.required && !m.ready)
  const block = $('models-required')
  block.hidden = !missing.length
  if (!missing.length) return
  const left = missing.reduce((sum, m) => sum + m.total - m.present, 0)
  $('models-required-text').textContent =
    `必須のモデルが${missing.length}つ足りません（あと ${megabytes(left)}）。落とし終わると、自動で読み込みます。`
  const download = $<HTMLButtonElement>('models-required-download')
  const startable = missing.filter((m) => m.canDownload && !progress.has(m.id))
  download.disabled = !startable.length
  download.textContent = startable.length ? '必須のモデルをまとめてダウンロード' : 'ダウンロードしています'
  download.onclick = () => {
    for (const m of startable) {
      progress.set(m.id, { id: m.id, file: '', received: m.present, total: m.total })
      void window.jaen.downloadModel(m.id)
    }
    void renderModels()
  }
}

function openModels(): void {
  void renderModels()
  const dialog = $<HTMLDialogElement>('models')
  if (!dialog.open) dialog.showModal()
}

// -- 画面の確認（scripts/shot.mjs）---------------------------------------------------

async function runShot(): Promise<boolean> {
  const shot = await window.jaen.shotGet()
  if (!shot) return false
  services = await window.jaen.getState()
  await refreshInputs()
  modelReady = true
  modelState = { tone: 'ok', text: '準備完了（記録したイベント）' }
  for (const event of shot.events) handle(event as unknown as ServerEvent)
  for (const value of [1.1, 0.9]) push(settleLatencies, value)
  updateControls()
  render()
  if (shot.open === 'recording') {
    // 録音中の見た目だけを作る（音は流さない）
    $('start').classList.add('on')
    $('start-label').textContent = '停止'
    $('level').style.setProperty('--level', '1.35')
    $('status-text').textContent = '聞いています'
  } else if (shot.open === 'menu') $('menu').showPopover()
  else if (shot.open === 'status') $('status-panel').showPopover()
  else if (shot.open === 'glossary') {
    glossary = { terms: [{ ja: 'ラス・カニタス', reading: ['らすかにたす'], en: 'Las Cañitas' }, { ja: 'サブカルチャー', en: 'subculture' }] }
    openGlossary()
  } else if (shot.open) $(`${shot.open}-open`).click()
  setTimeout(() => void window.jaen.shotReady(), shot.open === 'models' ? 500 : 50)
  return true
}

// -- wiring -------------------------------------------------------------------------

async function init(): Promise<void> {
  document.body.classList.add(`platform-${window.jaen.platform}`)
  settings = await window.jaen.getSettings()
  subs.mode = settings.pendingDisplay ?? 'stable'
  glossary = await window.jaen.getGlossary()
  applyView()
  $<HTMLSelectElement>('input').onchange = onInputChange
  $<HTMLInputElement>('wav').onchange = (e) => selectWav((e.target as HTMLInputElement).files?.[0] ?? null)
  $('start').onclick = () => (source ? stop() : void start())
  $('text-smaller').onclick = () => changeTextSize(-1)
  $('text-larger').onclick = () => changeTextSize(1)
  $('swap').onclick = swapLanes
  let overlayOpen = false
  $('overlay').onclick = async () => {
    overlayOpen = await window.jaen.setOverlay(!overlayOpen)
    $('overlay').setAttribute('aria-pressed', String(overlayOpen))
    render()
  }
  window.jaen.onOverlayClosed(() => {
    overlayOpen = false
    $('overlay').setAttribute('aria-pressed', 'false')
  })
  // メニューの項目を押したら、メニューを閉じてから開く
  const fromMenu = (action: () => void) => () => {
    $('menu').hidePopover()
    action()
  }
  $('clear').onclick = fromMenu(() => {
    subs.clear()
    render()
  })
  $('settings-open').onclick = fromMenu(openSettings)
  $('settings-apply').onclick = () => void applySettings()
  $('glossary-open').onclick = fromMenu(openGlossary)
  $('models-open').onclick = fromMenu(openModels)
  $('models-dir-change').onclick = async () => {
    await window.jaen.chooseModelsDir()
    void renderModels()
  }
  $('services-restart').onclick = () => void window.jaen.restartServices()
  window.jaen.onE2eShow((name) => {
    if (name === 'models') $('models-open').click()
  })
  let modelsQueued = false
  window.jaen.onModelProgress((p) => {
    progress.set(p.id, p)
    if (p.done) progress.delete(p.id)
    if (p.error) log('models', `${p.id}: ${p.error}`)
    if (!$<HTMLDialogElement>('models').open || modelsQueued) return
    modelsQueued = true
    setTimeout(() => {
      modelsQueued = false
      void renderModels()
    }, 300)
  })
  $('term-add').onclick = () => $('terms').append(termRow({ ja: '' }))
  $('glossary-save').onclick = () => void saveGlossary()
  const openLog = () => {
    $('log-text').textContent = logLines.join('\n')
    $<HTMLDialogElement>('log').showModal()
  }
  $('log-open').onclick = fromMenu(openLog)
  $('banner-log').onclick = openLog
  $('banner-close').onclick = hideBanner
  window.jaen.onLog((source, line) => log(source, line))
  window.jaen.onState(renderServices)
  if (await runShot()) return
  renderServices(await window.jaen.getState())
  navigator.mediaDevices.addEventListener('devicechange', () => void refreshInputs())
  await refreshInputs()
  updateControls()
  render()
  await runE2e()
}

void init()
