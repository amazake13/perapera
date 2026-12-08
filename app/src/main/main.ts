import { app, BrowserWindow, desktopCapturer, dialog, ipcMain, nativeTheme, screen, session, shell, systemPreferences } from 'electron'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { createPlayer, E2eSource, play, prepareAudio } from './e2e'
import { Downloader, loadManifest, missingRequired, status as modelStatus } from './models'
import { defaultServerArgs, printPaths, Services } from './services'
import { AppSettings, loadGlossary, loadSettings, saveGlossary, saveSettings } from './settings'

let main: BrowserWindow | null = null
let overlay: BrowserWindow | null = null
let settings: AppSettings
let services: Services
let quitting = false
let exitCode = 0
let modelsDir = ''
let downloader: Downloader

// 通しのテスト（scripts/e2e.mjs）。入力元が mic / system のときは、WAV の前後に無音を足したものを使う（e2e.ts）
const e2eWav = process.env.JAEN_LIVE_E2E_WAV
const e2eSource = (process.env.JAEN_LIVE_E2E_SOURCE || 'wav') as E2eSource
const e2eAudio = e2eWav && e2eSource !== 'wav' ? prepareAudio(e2eWav) : null
let e2ePlayer: BrowserWindow | null = null
if (e2eAudio && e2eSource === 'mic') {
  // スイッチは ready の前に足す。--disable-audio-input で入力を偽のストリームにし（media/audio/audio_manager_base.cc）、
  // その中身を WAV にする。--use-fake-device-for-media-stream では macOS で音声スレッドが止まった
  app.commandLine.appendSwitch('disable-audio-input')
  app.commandLine.appendSwitch('use-file-for-fake-audio-capture', `${e2eAudio.path}%noloop`)
  // 録音の装置が1つもない PC（CI の Windows）では、装置の一覧が空で getUserMedia が「Requested device not found」になる。
  // このスイッチで一覧を偽の装置にする（content/browser/renderer_host/media/media_devices_manager.cc の GetFakeAudioDevices）
  if (process.platform !== 'darwin') app.commandLine.appendSwitch('use-fake-device-for-media-stream')
  // 偽のマイクは音声のプロセスの中で WAV を読む。そのプロセスのサンドボックス（Mac・Windows で既定で有効。
  // content_features.cc の kAudioServiceSandbox）では読めず、無音になった（simple_sources.cc の FileSource は読めないと 0 フレーム）
  app.commandLine.appendSwitch('disable-features', 'AudioServiceSandbox')
}

// モデルのフォルダ：設定 → Python の既定（あれば）→ アプリのデータフォルダ
async function resolveModelsDir(): Promise<string> {
  if (settings.modelsDir) return settings.modelsDir
  try {
    const dir = (await printPaths(settings)).models_dir
    if (existsSync(dir)) return dir
  } catch {
    // Python 環境がまだない
  }
  const dir = join(app.getPath('userData'), 'models')
  settings = { ...settings, modelsDir: dir }
  saveSettings(settings)
  return dir
}

// 画面の確認用（scripts/shot.mjs）：モデルを動かさず、記録したサイドカーのイベントを流して PNG を撮る
const shotEvents = process.env.JAEN_LIVE_SHOT_EVENTS
if (shotEvents && process.env.JAEN_LIVE_SHOT_THEME) nativeTheme.themeSource = process.env.JAEN_LIVE_SHOT_THEME as 'light' | 'dark'

// 窓の地の色（styles.css の --ground と同じ）。読み込む前の一瞬と、Windows のタイトルバーの色に使う
const GROUND = { light: '#f6f7f9', dark: '#0e1219' }
const INK = { light: '#161b26', dark: '#eceff4' }
const TITLEBAR_HEIGHT = 52

function themed<T>(values: { light: T; dark: T }): T {
  return nativeTheme.shouldUseDarkColors ? values.dark : values.light
}

const LOG_LINES = 400
const logBuffer: [string, string][] = []

function send(window: BrowserWindow | null, channel: string, ...args: unknown[]): void {
  if (window && !window.isDestroyed()) window.webContents.send(channel, ...args)
}

function createMain(): void {
  const [width, height] = (process.env.JAEN_LIVE_SHOT_SIZE ?? '1180x780').split('x').map(Number)
  main = new BrowserWindow({
    width,
    height,
    minWidth: 760,
    minHeight: 480,
    title: 'perapera',
    backgroundColor: themed(GROUND),
    // タイトルバーは窓の中に描く（上の帯をつかんで動かす）。Mac は信号機のボタンだけ残す
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'hidden',
    trafficLightPosition: { x: 18, y: 18 },
    titleBarOverlay:
      process.platform === 'darwin' ? undefined : { color: themed(GROUND), symbolColor: themed(INK), height: TITLEBAR_HEIGHT },
    webPreferences: { preload: join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true },
  })
  nativeTheme.on('updated', () => {
    if (!main || main.isDestroyed()) return
    main.setBackgroundColor(themed(GROUND))
    if (process.platform !== 'darwin') main.setTitleBarOverlay({ color: themed(GROUND), symbolColor: themed(INK), height: TITLEBAR_HEIGHT })
  })
  // ライセンスなどのリンクは、アプリの中に窓を作らずに既定のブラウザで開く
  main.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('https://')) void shell.openExternal(url)
    return { action: 'deny' }
  })
  main.webContents.on('will-navigate', (event) => event.preventDefault())
  // 通しのテストでは、レンダラーのコンソールも端末に出す（入力が開けないときなどの手がかり）
  if (e2eWav) main.webContents.on('console-message', (details) => console.log(`[renderer ${details.level}] ${details.message}`))
  void main.loadFile(join(__dirname, 'index.html'))
  main.on('closed', () => {
    main = null
    overlay?.close()
  })
}

function createOverlay(): BrowserWindow {
  const { workArea } = screen.getPrimaryDisplay()
  const width = Math.round(workArea.width * 0.7)
  const height = 200
  const window = new BrowserWindow({
    width,
    height,
    x: workArea.x + Math.round((workArea.width - width) / 2),
    y: workArea.y + workArea.height - height - 40,
    frame: false,
    transparent: true,
    resizable: true,
    hasShadow: false,
    skipTaskbar: true,
    focusable: true,
    webPreferences: { preload: join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true },
  })
  // 'screen-saver' はフルスクリーンのアプリの上にも出る段階
  window.setAlwaysOnTop(true, 'screen-saver')
  window.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true })
  void window.loadFile(join(__dirname, 'overlay.html'))
  window.webContents.on('did-finish-load', () => send(window, 'overlay:style', settings.overlay))
  window.on('closed', () => {
    overlay = null
    send(main, 'overlay:closed')
  })
  return window
}

function setupMedia(): void {
  const ses = session.defaultSession
  ses.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media' || permission === 'display-capture')
  })
  ses.setPermissionCheckHandler((_wc, permission) => permission === 'media' || permission === 'display-capture')
  // システム音声：getDisplayMedia を、画面全体＋ loopback の音声で許可する。
  // Mac は macOS 14.2 以降で CoreAudio Tap（Electron 39 以降の既定）。許可がないと、音声トラックは
  // 終わった状態で作られて何も届かない（エラーにはならない）。レンダラーで検出して知らせる。
  ses.setDisplayMediaRequestHandler((_request, callback) => {
    if (e2ePlayer) {
      // 通しのテスト：画面と loopback の代わりに、WAV を鳴らしている隠した窓の映像と音声を渡す
      const frame = e2ePlayer.webContents.mainFrame
      callback({ video: frame, audio: frame })
      return
    }
    desktopCapturer
      .getSources({ types: ['screen'] })
      .then((sources) => callback(sources.length ? { video: sources[0], audio: 'loopback' } : null))
      .catch(() => callback(null))
  })
}

function setupIpc(): void {
  ipcMain.handle('state:get', () => services.state)
  ipcMain.handle('settings:get', () => settings)
  ipcMain.handle('settings:save', async (_e, next: AppSettings, restart: boolean) => {
    const translateChanged = next.translate !== settings.translate
    const argsChanged = JSON.stringify(next.serverArgs) !== JSON.stringify(settings.serverArgs)
    settings = next
    saveSettings(settings)
    send(overlay, 'overlay:style', settings.overlay)
    if (restart || translateChanged || argsChanged) await services.apply(settings)
  })
  ipcMain.handle('glossary:get', () => loadGlossary())
  ipcMain.handle('glossary:save', (_e, glossary) => saveGlossary(glossary))
  ipcMain.handle('media:ask-microphone', async () => {
    if (e2eSource === 'mic') return true // 偽のマイクは OS の許可が要らない
    // Windows は「デスクトップ アプリにマイクへのアクセスを許可する」の設定を読む（聞くことはできない）。切れていると音が届かない
    if (process.platform === 'win32') return systemPreferences.getMediaAccessStatus('microphone') !== 'denied'
    if (process.platform !== 'darwin') return true
    return systemPreferences.askForMediaAccess('microphone')
  })
  ipcMain.handle('media:status', () => {
    if (process.platform !== 'darwin' && process.platform !== 'win32') return { microphone: 'unknown', screen: 'unknown' }
    return {
      microphone: systemPreferences.getMediaAccessStatus('microphone'),
      screen: systemPreferences.getMediaAccessStatus('screen'),
    }
  })
  ipcMain.handle('overlay:set', (_e, open: boolean) => {
    if (open && !overlay) overlay = createOverlay()
    if (!open && overlay) overlay.close()
    return open
  })
  ipcMain.on('overlay:lines', (_e, lines) => send(overlay, 'overlay:lines', lines))
  ipcMain.handle('models:list', () => ({ dir: modelsDir, models: modelStatus(modelsDir) }))
  let downloadShot = false
  ipcMain.handle('models:download', async (_e, id: string) => {
    // 通しのテストの画面の確認：最初にダウンロードを始めたときのモデルの画面を残す
    const shot = process.env.JAEN_LIVE_E2E_SHOT
    if (shot && main && !downloadShot) {
      downloadShot = true
      writeFileSync(`${shot}-download.png`, (await main.webContents.capturePage()).toPNG())
    }
    const entry = loadManifest().find((m) => m.id === id)
    if (entry) void downloader.download(modelsDir, entry)
  })
  ipcMain.handle('models:cancel', (_e, id: string) => downloader.cancel(id))
  ipcMain.handle('models:import', async (_e, id: string) => {
    const entry = loadManifest().find((m) => m.id === id)
    const picked = await dialog.showOpenDialog(main!, { title: `${entry?.label} を取り込むフォルダ`, properties: ['openDirectory'] })
    if (entry && !picked.canceled && picked.filePaths[0]) void downloader.importFrom(modelsDir, entry, picked.filePaths[0])
  })
  ipcMain.handle('models:choose-dir', async () => {
    const picked = await dialog.showOpenDialog(main!, { title: 'モデルのフォルダ', properties: ['openDirectory', 'createDirectory'] })
    if (picked.canceled || !picked.filePaths[0]) return modelsDir
    modelsDir = picked.filePaths[0]
    settings = { ...settings, modelsDir }
    saveSettings(settings)
    await services.apply(settings)
    return modelsDir
  })
  ipcMain.handle('services:restart', () => services.apply(settings))
  ipcMain.handle('shot:get', () => {
    if (!shotEvents) return null
    const upto = Number(process.env.JAEN_LIVE_SHOT_UPTO || Infinity)
    const events = readFileSync(shotEvents, 'utf-8').split('\n').filter(Boolean).slice(0, upto).map((line) => JSON.parse(line))
    return { events, open: process.env.JAEN_LIVE_SHOT_OPEN || null }
  })
  ipcMain.handle('shot:ready', async () => {
    const out = process.env.JAEN_LIVE_SHOT_OUT!
    await new Promise((r) => setTimeout(r, 400)) // 字体を読み終えるのを待つ
    if (main) writeFileSync(out, (await main.webContents.capturePage()).toPNG())
    if (overlay) writeFileSync(out.replace(/\.png$/, '-overlay.png'), (await overlay.webContents.capturePage()).toPNG())
    app.quit()
  })
  const e2eOut = process.env.JAEN_LIVE_E2E_OUT
  ipcMain.handle('e2e:get', () => {
    if (!e2eWav) return null
    if (e2eSource === 'wav') return { source: e2eSource, name: basename(e2eWav), bytes: readFileSync(e2eWav), seconds: 0 }
    return { source: e2eSource, name: basename(e2eWav), seconds: e2eAudio!.seconds }
  })
  // レンダラーが入力を開いたあとに呼ぶ。system はここで鳴らし始める（mic の偽のマイクは開いたときから流れている）
  ipcMain.handle('e2e:started', async () => {
    if (e2ePlayer) await play(e2ePlayer)
  })
  ipcMain.handle('e2e:done', async (_e, result: { settled: unknown[]; translations: unknown[]; error?: string }) => {
    if (result.error) {
      console.error(`e2e: サイドカーのエラー: ${result.error}`)
      exitCode = 1
      app.quit()
      return
    }
    const shot = process.env.JAEN_LIVE_E2E_SHOT // 画面の確認用：メインと字幕ウィンドウを PNG で残す
    if (shot) {
      await new Promise((r) => setTimeout(r, 500))
      if (main) writeFileSync(`${shot}-main.png`, (await main.webContents.capturePage()).toPNG())
      if (overlay) writeFileSync(`${shot}-overlay.png`, (await overlay.webContents.capturePage()).toPNG())
      if (main) {
        send(main, 'e2e:show', 'models')
        await new Promise((r) => setTimeout(r, 1000))
        writeFileSync(`${shot}-models.png`, (await main.webContents.capturePage()).toPNG())
      }
    }
    if (e2eOut) {
      const lines = (rows: unknown[]) => rows.map((row) => JSON.stringify(row) + '\n').join('')
      writeFileSync(e2eOut, lines(result.settled), 'utf-8')
      writeFileSync(e2eOut.replace(/\.jsonl$/, '') + '.translations.jsonl', lines(result.translations), 'utf-8')
    }
    app.quit()
  })
}

app.whenReady().then(async () => {
  settings = loadSettings(defaultServerArgs())
  if (process.env.JAEN_LIVE_SHOT_SETTINGS) settings = { ...settings, ...JSON.parse(process.env.JAEN_LIVE_SHOT_SETTINGS) }
  if (process.env.JAEN_LIVE_E2E_ARGS) {
    const args = JSON.parse(process.env.JAEN_LIVE_E2E_ARGS) as string[]
    if (args.length) settings = { ...settings, serverArgs: args }
  }
  downloader = new Downloader((progress) => {
    send(main, 'models:progress', progress)
    // 必須のモデルを待っていたなら、揃ったところで起動する
    if (progress.done && services.state.sidecar.state === 'waiting' && !missingRequired(modelsDir).length) {
      void services.apply(settings)
    }
  })
  modelsDir = await resolveModelsDir()
  services = new Services(
    settings,
    (state) => send(main, 'state', state),
    (source, line) => {
      logBuffer.push([source, line])
      if (logBuffer.length > LOG_LINES) logBuffer.shift()
      send(main, 'log', source, line)
    },
    () => {
      const missing = missingRequired(modelsDir)
      return missing.length ? `必須のモデルがありません：${missing.map((m) => m.label).join('、')}` : null
    },
  )
  if (e2eAudio && e2eSource === 'system') e2ePlayer = createPlayer(e2eAudio.path)
  if (e2eWav) {
    // 通しのテストが終わらないとき（入力が開けないまま待つなど）に止める。既定 15 分
    const limit = Number(process.env.JAEN_LIVE_E2E_TIMEOUT || 900)
    setTimeout(() => {
      console.error(`e2e: ${limit} 秒で終わらなかった`)
      exitCode = 1
      app.quit()
    }, limit * 1000).unref()
  }
  setupMedia()
  setupIpc()
  createMain()
  if (shotEvents) {
    services.state.sidecar = { state: 'listening' }
    services.state.llama = { state: 'ready' }
    if (process.env.JAEN_LIVE_SHOT_OVERLAY) overlay = createOverlay()
    return
  }
  await services.start()
})

app.on('window-all-closed', () => app.quit())

app.on('before-quit', (event) => {
  if (quitting) return
  quitting = true
  event.preventDefault()
  // 子プロセスを確実に止めてから終わる（サイドカーは標準入力を閉じて待ち、だめならツリーごと止める）
  void services.stop().finally(() => app.exit(exitCode))
})

process.on('exit', () => services?.killNow())
