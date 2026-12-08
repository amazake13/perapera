// Python サイドカーと llama-server のコマンドを決めて、Supervisor で動かす。
// 開発中は手元の Python 環境（リポジトリの .venv）を使う。環境変数 JAEN_LIVE_SERVER で別のコマンドも指せる。
// インストーラーで入れたアプリでは、PyInstaller でまとめたサイドカー（resources/sidecar）を使う。
import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import { createServer } from 'node:net'
import { join, resolve } from 'node:path'
import { promisify } from 'node:util'
import { Command, Supervisor } from './supervisor'
import { AppSettings } from './settings'

const run = promisify(execFile)

// 開発中はリポジトリの直下。インストールしたアプリでは resources（dist/main.js は resources/app.asar/dist にある）。
// どちらにも assets/models と configs があり、サイドカーはここを作業フォルダにして動く
export const REPO_ROOT = resolve(__dirname, '..', '..')

export interface ServiceState {
  sidecar: { state: string; port?: number; detail?: string }
  llama: { state: string; url?: string; detail?: string }
}

function sidecarBase(settings: AppSettings): Command {
  // モデルのフォルダを設定で選んだときは、Python 側の既定（JAEN_LIVE_MODELS）を上書きする
  const env = settings.modelsDir ? { ...process.env, JAEN_LIVE_MODELS: settings.modelsDir } : process.env
  const override = process.env.JAEN_LIVE_SERVER
  if (override) return { cmd: override, args: [], cwd: REPO_ROOT, env }
  const bundled = join(REPO_ROOT, 'sidecar', process.platform === 'win32' ? 'jaen-live-server.exe' : 'jaen-live-server')
  if (existsSync(bundled)) return { cmd: bundled, args: [], cwd: REPO_ROOT, env }
  const venv =
    process.platform === 'win32'
      ? join(REPO_ROOT, '.venv', 'Scripts', 'jaen-live-server.exe')
      : join(REPO_ROOT, '.venv', 'bin', 'jaen-live-server')
  if (existsSync(venv)) return { cmd: venv, args: [], cwd: REPO_ROOT, env }
  return { cmd: 'uv', args: ['run', '--extra', 'onnx', '--extra', 'server', 'jaen-live-server'], cwd: REPO_ROOT, env }
}

export async function printPaths(settings: AppSettings): Promise<{ models_dir: string }> {
  const base = sidecarBase(settings)
  const { stdout } = await run(base.cmd, [...base.args, '--print-paths'], { cwd: base.cwd, env: base.env, windowsHide: true })
  return JSON.parse(stdout.trim().split('\n').pop()!)
}

export function defaultServerArgs(): string[] {
  // どちらも ONNX（CPU）で日英（ECAPA の言語判定）。Mac は fp32、Windows は INT8（configs/win-onnx.yaml）
  return process.platform === 'win32' ? ['--config', 'configs/win-onnx.yaml'] : ['--lid', 'ecapa']
}

function configArgs(settings: AppSettings): string[] {
  const sets = Object.entries(settings.overrides).flatMap(([key, value]) => ['--set', `${key}=${JSON.stringify(value)}`])
  return [...settings.serverArgs, ...sets]
}

function freePort(): Promise<number> {
  return new Promise((resolvePort, reject) => {
    const server = createServer()
    server.unref()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      server.close(() => (typeof address === 'object' && address ? resolvePort(address.port) : reject(new Error('no port'))))
    })
  })
}

async function waitHealthy(url: string, timeoutMs: number, alive: () => boolean): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (!alive()) throw new Error('llama-server exited while loading')
    try {
      const response = await fetch(`${url}/health`)
      if (response.status === 200) return
    } catch {
      // まだ待ち受けていない
    }
    await new Promise((r) => setTimeout(r, 300))
  }
  throw new Error('llama-server did not become ready')
}

export class Services {
  readonly state: ServiceState = { sidecar: { state: 'stopped' }, llama: { state: 'stopped' } }
  private llama: Supervisor | null = null
  private sidecar: Supervisor | null = null
  private llamaUrl: string | null = null
  private mtInSidecar = false // 翻訳の engine が onnx（CAT-Translate）：サイドカーの中で訳す

  constructor(
    private settings: AppSettings,
    private readonly notify: (state: ServiceState) => void,
    private readonly log: (source: string, line: string) => void,
    // 起動を待つ理由（必須のモデルが足りないなど）。あれば起動せずに waiting にする
    private readonly waitReason: () => string | null = () => null,
  ) {}

  async start(): Promise<void> {
    const reason = this.waitReason()
    if (reason) {
      this.update('sidecar', { state: 'waiting', port: undefined, detail: reason })
      return
    }
    if (this.settings.translate) await this.startLlama()
    await this.startSidecar()
  }

  async stop(): Promise<void> {
    await Promise.all([this.sidecar?.stop(), this.llama?.stop()])
  }

  killNow(): void {
    this.sidecar?.killNow()
    this.llama?.killNow()
  }

  async apply(settings: AppSettings): Promise<void> {
    this.settings = settings
    await this.stop()
    this.sidecar = this.llama = null
    this.llamaUrl = null
    this.mtInSidecar = false
    this.state.llama = { state: 'stopped' }
    await this.start()
  }

  private update<K extends keyof ServiceState>(part: K, value: ServiceState[K]): void {
    this.state[part] = { ...this.state[part], ...value }
    this.notify(this.state)
  }

  private async startLlama(): Promise<void> {
    const base = sidecarBase(this.settings)
    const port = await freePort()
    let printed: { argv: string[]; url: string; engine?: string; model?: string }
    try {
      // llama-server の引数はターミナル版と同じもの（Python の LlamaServer）を使う
      const args = [...base.args, ...configArgs(this.settings), '--set', `mt.server.port=${port}`, '--print-llama-command']
      const { stdout } = await run(base.cmd, args, { cwd: base.cwd, env: base.env, windowsHide: true })
      printed = JSON.parse(stdout.trim().split('\n').pop()!)
    } catch (e) {
      this.update('llama', { state: 'failed', detail: `翻訳なしで続けます：${e instanceof Error ? e.message : e}` })
      return
    }
    if (printed.engine === 'onnx') {
      // 読み込みはサイドカーがする（読めなければ、サイドカーが「翻訳なしで続けます」と知らせる）
      this.mtInSidecar = true
      this.update('llama', { state: 'ready', url: undefined, detail: `ONNX：${printed.model ?? ''}` })
      return
    }
    const [cmd, ...args] = printed.argv
    this.llama = new Supervisor({
      name: 'llama-server',
      command: async () => ({ cmd, args, cwd: REPO_ROOT }),
      onStderrLine: (line) => this.log('llama', line),
      onState: (state, detail) => this.update('llama', { state, detail, url: printed.url }),
    })
    await this.llama.start()
    try {
      await waitHealthy(printed.url, 180_000, () => this.llama?.running ?? false)
      this.llamaUrl = printed.url
      this.update('llama', { state: 'ready', url: printed.url, detail: undefined })
    } catch (e) {
      this.update('llama', { state: 'failed', detail: `翻訳なしで続けます：${e instanceof Error ? e.message : e}` })
      await this.llama.stop()
      this.llama = null
    }
  }

  private async startSidecar(): Promise<void> {
    const base = sidecarBase(this.settings)
    const mt = this.llamaUrl ? ['--translate', '--mt-url', this.llamaUrl] : this.mtInSidecar ? ['--translate'] : []
    this.sidecar = new Supervisor({
      name: 'jaen-live-server',
      command: async () => ({ ...base, args: [...base.args, ...configArgs(this.settings), ...mt] }),
      gracefulSeconds: 10,
      onStdoutLine: (line) => {
        try {
          const message = JSON.parse(line)
          if (message.type === 'listening') this.update('sidecar', { state: 'listening', port: message.port })
        } catch {
          this.log('sidecar', line)
        }
      },
      onStderrLine: (line) => this.log('sidecar', line),
      onState: (state, detail) => this.update('sidecar', { state, detail, ...(state === 'running' ? {} : { port: undefined }) }),
    })
    await this.sidecar.start()
  }
}
