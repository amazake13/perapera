// 子プロセス（Python サイドカー・llama-server）の起動・監視・終了。
// 落ちたら間隔を延ばしながら起動し直す。止めるときはプロセスツリーごと終わらせる
// （Windows は taskkill /T、Mac / Linux は別のプロセスグループにして、グループごとにシグナルを送る）。
import { ChildProcess, spawn, spawnSync } from 'node:child_process'
import { createInterface } from 'node:readline'

export interface Command {
  cmd: string
  args: string[]
  cwd?: string
  env?: NodeJS.ProcessEnv
}

export type ChildState = 'starting' | 'running' | 'restarting' | 'stopped' | 'failed'

export interface SupervisorOptions {
  name: string
  command: () => Promise<Command>
  onStdoutLine?: (line: string) => void
  onStderrLine?: (line: string) => void
  onState?: (state: ChildState, detail?: string) => void
  // 止めるときに、まず標準入力を閉じて自分で終わるのを待つ秒数（サイドカーは標準入力が閉じたら終わる）
  gracefulSeconds?: number
  maxBackoffSeconds?: number
}

export function killTree(pid: number): void {
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true })
    return
  }
  try {
    process.kill(-pid, 'SIGKILL')
  } catch {
    try {
      process.kill(pid, 'SIGKILL')
    } catch {
      // すでに終わっている
    }
  }
}

export class Supervisor {
  private child: ChildProcess | null = null
  private stopping = false
  private failures = 0
  private timer: NodeJS.Timeout | null = null
  private startedAt = 0

  constructor(private readonly options: SupervisorOptions) {}

  get pid(): number | undefined {
    return this.child?.pid
  }

  get running(): boolean {
    return this.child !== null && this.child.exitCode === null
  }

  async start(): Promise<void> {
    this.stopping = false
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    this.options.onState?.('starting')
    let command: Command
    try {
      command = await this.options.command()
    } catch (e) {
      this.options.onState?.('failed', String(e instanceof Error ? e.message : e))
      return
    }
    const child = spawn(command.cmd, command.args, {
      cwd: command.cwd,
      env: command.env ?? process.env,
      stdio: ['pipe', 'pipe', 'pipe'],
      detached: process.platform !== 'win32',
      windowsHide: true,
    })
    this.child = child
    this.startedAt = Date.now()
    if (this.options.onStdoutLine) createInterface({ input: child.stdout! }).on('line', this.options.onStdoutLine)
    else child.stdout!.resume()
    if (this.options.onStderrLine) createInterface({ input: child.stderr! }).on('line', this.options.onStderrLine)
    else child.stderr!.resume()
    child.stdin!.on('error', () => {})
    child.on('error', (e) => this.options.onState?.('failed', `${this.options.name}: ${e.message}`))
    child.on('spawn', () => this.options.onState?.('running'))
    child.on('exit', (code, signal) => {
      if (this.child === child) this.child = null
      if (this.stopping) {
        this.options.onState?.('stopped')
        return
      }
      // 30 秒以上動いていれば、続けて落ちたとは数えない
      this.failures = Date.now() - this.startedAt > 30_000 ? 1 : this.failures + 1
      const wait = Math.min(this.options.maxBackoffSeconds ?? 30, 2 ** (this.failures - 1))
      this.options.onState?.('restarting', `${this.options.name} exited (code ${code}, signal ${signal}); restart in ${wait}s`)
      this.timer = setTimeout(() => void this.start(), wait * 1000)
    })
  }

  async stop(): Promise<void> {
    this.stopping = true
    if (this.timer) clearTimeout(this.timer)
    this.timer = null
    const child = this.child
    if (!child || child.exitCode !== null || child.pid === undefined) return
    const exited = new Promise<void>((resolve) => child.once('exit', () => resolve()))
    const grace = this.options.gracefulSeconds ?? 0
    if (grace > 0) {
      child.stdin?.end()
      const done = await Promise.race([exited.then(() => true), sleep(grace * 1000).then(() => false)])
      if (done) return
    }
    killTree(child.pid)
    await Promise.race([exited, sleep(3000)])
  }

  // アプリが突然終わるとき（同期で呼ぶ）
  killNow(): void {
    this.stopping = true
    if (this.child?.pid !== undefined && this.child.exitCode === null) killTree(this.child.pid)
  }

  async restart(): Promise<void> {
    await this.stop()
    this.failures = 0
    await this.start()
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}
