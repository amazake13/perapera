// モデルの用意（assets/models/manifest.json）：URL のあるものは落とし（途中からの再開と sha256 の確認つき）、
// 小さなファイル（asset）はリポジトリの assets/models から写し、URL のないものはフォルダから取り込む。
// 並びは Python の JAEN_LIVE_MODELS と同じ。
import { createHash } from 'node:crypto'
import { copyFileSync, createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { Readable } from 'node:stream'
import { REPO_ROOT } from './services'

export interface ModelFile {
  path: string
  url?: string
  size?: number
  sha256?: string
  asset?: boolean
}

export interface ModelEntry {
  id: string
  label: string
  use: string
  license: string
  license_url: string
  import_note?: string
  optional?: boolean | string[] // string[]：その OS（process.platform）でだけ任意（既定の設定が使わない）
  files: ModelFile[]
}

export interface ModelStatus extends ModelEntry {
  required: boolean // この OS の既定の設定で使う
  total: number
  present: number // 揃っているバイト数（asset を除く）
  ready: boolean
  canDownload: boolean
}

export interface Progress {
  id: string
  file: string
  received: number
  total: number
  done?: boolean
  error?: string
}

const ASSETS = join(REPO_ROOT, 'assets', 'models')

export function loadManifest(): ModelEntry[] {
  return JSON.parse(readFileSync(join(ASSETS, 'manifest.json'), 'utf-8')).models
}

function sizeOf(path: string): number {
  try {
    return statSync(path).size
  } catch {
    return -1
  }
}

function fileReady(dir: string, file: ModelFile): boolean {
  const size = sizeOf(join(dir, file.path))
  return file.size === undefined ? size >= 0 : size === file.size
}

export function isRequired(entry: ModelEntry, platform: string = process.platform): boolean {
  return !(Array.isArray(entry.optional) ? entry.optional.includes(platform) : entry.optional)
}

export function status(dir: string): ModelStatus[] {
  return loadManifest().map((entry) => {
    const weights = entry.files.filter((f) => !f.asset)
    return {
      ...entry,
      required: isRequired(entry),
      total: weights.reduce((sum, f) => sum + (f.size ?? 0), 0),
      present: weights.filter((f) => fileReady(dir, f)).reduce((sum, f) => sum + (f.size ?? 0), 0),
      ready: entry.files.every((f) => fileReady(dir, f)),
      canDownload: weights.every((f) => f.url),
    }
  })
}

export function missingRequired(dir: string): ModelStatus[] {
  return status(dir).filter((m) => m.required && !m.ready)
}

async function sha256(path: string): Promise<string> {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(path)) hash.update(chunk as Buffer)
  return hash.digest('hex')
}

function copyAssets(dir: string, entry: ModelEntry): void {
  for (const file of entry.files.filter((f) => f.asset)) {
    const target = join(dir, file.path)
    mkdirSync(dirname(target), { recursive: true })
    copyFileSync(join(ASSETS, file.path), target)
  }
}

export class Downloader {
  private aborts = new Map<string, AbortController>()

  constructor(private readonly onProgress: (progress: Progress) => void) {}

  cancel(id: string): void {
    this.aborts.get(id)?.abort()
  }

  async download(dir: string, entry: ModelEntry): Promise<void> {
    const abort = new AbortController()
    this.aborts.set(entry.id, abort)
    try {
      for (const file of entry.files) {
        if (file.asset || fileReady(dir, file)) continue
        if (!file.url) throw new Error(`${file.path} は落とせません（フォルダから取り込んでください）`)
        await this.fetchFile(dir, entry.id, file, abort.signal)
      }
      copyAssets(dir, entry)
      this.onProgress({ id: entry.id, file: '', received: 0, total: 0, done: true })
    } catch (e) {
      this.onProgress({ id: entry.id, file: '', received: 0, total: 0, error: e instanceof Error ? e.message : String(e) })
    } finally {
      this.aborts.delete(entry.id)
    }
  }

  private async fetchFile(dir: string, id: string, file: ModelFile, signal: AbortSignal): Promise<void> {
    const target = join(dir, file.path)
    const part = `${target}.part`
    mkdirSync(dirname(target), { recursive: true })
    let offset = Math.max(0, sizeOf(part))
    if (file.size !== undefined && offset > file.size) offset = 0
    const response = await fetch(file.url!, { headers: offset ? { Range: `bytes=${offset}-` } : {}, signal, redirect: 'follow' })
    if (!(response.ok || response.status === 206) || !response.body) throw new Error(`${file.url}: HTTP ${response.status}`)
    if (offset && response.status !== 206) offset = 0 // 再開できないサーバー：最初から
    const total = file.size ?? offset + Number(response.headers.get('content-length') ?? 0)
    const out = createWriteStream(part, { flags: offset ? 'a' : 'w' })
    let received = offset
    let last = 0
    try {
      for await (const chunk of Readable.fromWeb(response.body as never)) {
        received += (chunk as Buffer).length
        if (!out.write(chunk)) await new Promise<void>((r) => out.once('drain', () => r()))
        if (Date.now() - last > 250) {
          last = Date.now()
          this.onProgress({ id, file: file.path, received, total })
        }
      }
    } finally {
      await new Promise<void>((r) => out.end(() => r()))
    }
    this.onProgress({ id, file: file.path, received, total })
    if (file.size !== undefined && sizeOf(part) !== file.size) throw new Error(`${file.path}: 大きさが合いません`)
    if (file.sha256 && (await sha256(part)) !== file.sha256) {
      renameSync(part, `${part}.bad`)
      throw new Error(`${file.path}: sha256 が合いません`)
    }
    renameSync(part, target)
  }

  // フォルダ（tools/pack_models.py で写したもの。同じ並び）から取り込む
  async importFrom(dir: string, entry: ModelEntry, folder: string): Promise<void> {
    try {
      for (const file of entry.files.filter((f) => !f.asset)) {
        if (fileReady(dir, file)) continue
        const source = join(folder, file.path)
        if (!existsSync(source)) throw new Error(`${source} がありません`)
        if (file.size !== undefined && sizeOf(source) !== file.size) throw new Error(`${source}: 大きさが合いません`)
        this.onProgress({ id: entry.id, file: file.path, received: 0, total: file.size ?? 0 })
        if (file.sha256 && (await sha256(source)) !== file.sha256) throw new Error(`${source}: sha256 が合いません`)
        const target = join(dir, file.path)
        mkdirSync(dirname(target), { recursive: true })
        copyFileSync(source, target)
        this.onProgress({ id: entry.id, file: file.path, received: file.size ?? 0, total: file.size ?? 0 })
      }
      copyAssets(dir, entry)
      this.onProgress({ id: entry.id, file: '', received: 0, total: 0, done: true })
    } catch (e) {
      this.onProgress({ id: entry.id, file: '', received: 0, total: 0, error: e instanceof Error ? e.message : String(e) })
    }
  }
}
