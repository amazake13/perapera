// preload が window.jaen に出す API（メインプロセスとの IPC）。レンダラーとオーバーレイで共通。
import type { AppSettings, GlossaryData } from '../main/settings'
import type { ModelStatus, Progress } from '../main/models'
import type { ServiceState } from '../main/services'

export type { AppSettings, GlossaryData, ModelStatus, Progress, ServiceState }

export interface OverlayLine {
  lang: string | null
  text: string
  pending: boolean
  translation?: string
}

export interface JaenApi {
  platform: string
  getState(): Promise<ServiceState>
  onState(callback: (state: ServiceState) => void): void
  onLog(callback: (source: string, line: string) => void): void
  getSettings(): Promise<AppSettings>
  saveSettings(settings: AppSettings, restart: boolean): Promise<void>
  getGlossary(): Promise<GlossaryData>
  saveGlossary(glossary: GlossaryData): Promise<void>
  askMicrophone(): Promise<boolean>
  mediaStatus(): Promise<{ microphone: string; screen: string }>
  setOverlay(open: boolean): Promise<boolean>
  onOverlayClosed(callback: () => void): void
  sendOverlay(lines: OverlayLine[]): void
  onOverlayLines(callback: (lines: OverlayLine[]) => void): void
  onOverlayStyle(callback: (style: AppSettings['overlay']) => void): void
  listModels(): Promise<{ dir: string; models: ModelStatus[] }>
  downloadModel(id: string): Promise<void>
  cancelModel(id: string): Promise<void>
  importModel(id: string): Promise<void>
  chooseModelsDir(): Promise<string>
  onModelProgress(callback: (progress: Progress) => void): void
  restartServices(): Promise<void>
  // 通しのテスト（scripts/e2e.mjs）：WAV を自動で流し、確定と訳文を書き出して終わる
  e2eGet(): Promise<{ source: 'wav' | 'mic' | 'system'; name: string; bytes?: Uint8Array; seconds: number } | null>
  e2eStarted(): Promise<void>
  onE2eShow(callback: (name: string) => void): void // 画面の確認用：ダイアログを開く
  e2eDone(result: { settled: unknown[]; translations: unknown[]; error?: string }): Promise<void>
  // 画面の確認（scripts/shot.mjs）：記録したイベントを流して撮る
  shotGet(): Promise<{ events: Record<string, unknown>[]; open: string | null } | null>
  shotReady(): Promise<void>
}

declare global {
  interface Window {
    jaen: JaenApi
  }
}
