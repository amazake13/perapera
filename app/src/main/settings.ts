// アプリの設定（userData/settings.json）と用語集（userData/glossary.json）。
import { app } from 'electron'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

export interface AppSettings {
  serverArgs: string[] // jaen-live-server に渡す引数（--config など）
  overrides: Record<string, unknown> // 設定画面で変えた項目（--set key=value にして渡す）
  translate: boolean
  overlay: { opacity: number; fontSize: number }
  pendingDisplay?: 'stable' | 'all' | 'none' // 話している途中の文字の出し方（renderer/subtitles.ts）
  textSize?: number // 会話の文字の大きさ（px）
  swapLanes?: boolean // 左に English、右に日本語
  modelsDir?: string // 空なら Python の既定（環境変数 JAEN_LIVE_MODELS か、config.py の MODELS_DIR）
}

export interface GlossaryTerm {
  ja: string
  reading?: string[]
  en?: string
}

export interface GlossaryData {
  terms: GlossaryTerm[]
  alpha?: number
}

function file(name: string): string {
  const dir = app.getPath('userData')
  mkdirSync(dir, { recursive: true })
  return join(dir, name)
}

function readJson<T>(name: string, fallback: T): T {
  const path = file(name)
  if (!existsSync(path)) return fallback
  try {
    return { ...fallback, ...JSON.parse(readFileSync(path, 'utf-8')) }
  } catch {
    return fallback
  }
}

// 実装は ONNX だけにした（ステップ10）。前に設定画面で選んだ runtime と device は外す
const RETIRED_OVERRIDES = ['runtime', 'device']

export function loadSettings(defaultServerArgs: string[]): AppSettings {
  const settings = readJson<AppSettings>('settings.json', {
    serverArgs: defaultServerArgs,
    overrides: {},
    translate: true,
    overlay: { opacity: 0.6, fontSize: 28 },
  })
  const overrides = Object.fromEntries(Object.entries(settings.overrides).filter(([key]) => !RETIRED_OVERRIDES.includes(key)))
  return { ...settings, overrides }
}

export function saveSettings(settings: AppSettings): void {
  writeFileSync(file('settings.json'), JSON.stringify(settings, null, 1), 'utf-8')
}

export function loadGlossary(): GlossaryData {
  return readJson<GlossaryData>('glossary.json', { terms: [] })
}

export function saveGlossary(glossary: GlossaryData): void {
  writeFileSync(file('glossary.json'), JSON.stringify(glossary, null, 1), 'utf-8')
}
