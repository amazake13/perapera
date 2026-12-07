// サイドカーからのイベント（src/jaen_live/core/events.py と同じ形）と、字幕の行の状態。

export interface PendingEvent { type: 'pending'; phrase_id: number; lang: string | null; text: string; stable_len: number }
export interface SettledEvent { type: 'settled'; phrase_id: number; lang: string | null; text: string; by_pause?: boolean }
export interface TranslationEvent {
  type: 'translation'; sentence_id: number; src_lang: string; src: string; tgt: string; phrase_ids?: number[]
}
export interface MetricsEvent { type: 'metrics'; kind?: string; [key: string]: unknown }
export interface StatusEvent { type: 'status'; state?: string; message?: string; [key: string]: unknown }
export interface ConfigEvent { type: 'config'; config: Record<string, unknown> }
export type ServerEvent = PendingEvent | SettledEvent | TranslationEvent | MetricsEvent | StatusEvent | ConfigEvent

export interface Row {
  phraseId: number
  lang: string | null
  text: string // 最新の途中結果（確定したら確定のテキスト）
  stableLen: number
  settled: boolean
  translations: string[]
  shown: string // 'stable' で出している途中の文字
  recent: string[] // 直近の途中結果（同じ言語のものだけ）
}

// 話している途中の文字の出し方。途中結果は読み直すたびに、前の部分まで書き換わることがある（読点が入る、
// 「1日」が「一日」になるなど）。
//   stable：続けて AGREE 回の途中結果に共通する先頭だけを出す（LocalAgreement。Macháček ら 2023）。
//           出した文字は、続きを足すだけにする（大文字小文字・空白・句読点だけの違いは無視する）。
//           中身が食い違ったときは、それより長い共通部分が出るまで変えない
//   all：最新の途中結果をそのまま出す（共通する先頭は濃く、残りは薄く）
//   none：確定するまで出さない
export type PendingDisplay = 'stable' | 'all' | 'none'
export const AGREE = 2

function commonPrefix(texts: string[]): string {
  let prefix = texts[0]
  for (const text of texts.slice(1)) {
    let i = 0
    while (i < prefix.length && i < text.length && prefix[i] === text[i]) i++
    prefix = prefix.slice(0, i)
  }
  return prefix
}

// 英語の単語の途中（"favor" の先が "ite" に続くなど）で切れていたら、その単語の前まで戻す
function wordBoundary(agreed: string, latest: string): string {
  const word = /[A-Za-z0-9']/
  if (agreed.length >= latest.length || !word.test(agreed.slice(-1)) || !word.test(latest[agreed.length])) return agreed
  const cut = agreed.search(/[A-Za-z0-9']+$/)
  return agreed.slice(0, cut)
}

const IGNORED = /[\s\p{P}]/u

// agreed が shown の続きなら（大文字小文字・空白・句読点の違いは無視）、shown の後ろに続きを足したものを返す
function extend(shown: string, agreed: string): string | null {
  let j = 0
  for (const c of shown) {
    if (IGNORED.test(c)) continue
    while (j < agreed.length && IGNORED.test(agreed[j])) j++
    if (j >= agreed.length || c.toLowerCase() !== agreed[j].toLowerCase()) return null
    j++
  }
  // shown が句読点や空白で終わっていれば、続きの頭の句読点や空白は重ねない（「、、」や二重の空白になる）
  if (shown && IGNORED.test(shown[shown.length - 1])) while (j < agreed.length && IGNORED.test(agreed[j])) j++
  return shown + agreed.slice(j)
}

export interface Display {
  stable: string
  unstable: string
  more: boolean // まだ出していない続きがある（「…」を出す）
}

export class Subtitles {
  rows: Row[] = []
  private byPhrase = new Map<number, Row>()

  constructor(
    private readonly limit = 200,
    public mode: PendingDisplay = 'stable',
  ) {}

  private row(phraseId: number, lang: string | null): Row {
    let row = this.byPhrase.get(phraseId)
    if (!row) {
      row = { phraseId, lang, text: '', stableLen: 0, settled: false, translations: [], shown: '', recent: [] }
      this.byPhrase.set(phraseId, row)
      this.rows.push(row)
      this.rows.sort((a, b) => a.phraseId - b.phraseId)
      while (this.rows.length > this.limit) this.byPhrase.delete(this.rows.shift()!.phraseId)
    }
    return row
  }

  pending(event: PendingEvent): void {
    const row = this.row(event.phrase_id, event.lang)
    if (row.settled) return // 確定の後に遅れて届いた途中結果
    const lang = event.lang ?? row.lang
    if (lang !== row.lang) {
      // 言語の判定で読むモデルが替わった：前のモデルの結果は比べない
      row.recent = []
      row.shown = ''
    }
    row.lang = lang
    row.text = event.text
    row.stableLen = Math.min(event.stable_len, event.text.length)
    row.recent = [...row.recent, event.text].slice(-AGREE)
    if (row.recent.length < AGREE) return
    let agreed = wordBoundary(commonPrefix(row.recent), event.text)
    // 読んだ音声の終わりに付いた句読点は、続きが来ると消えることが多い
    if (agreed.length === event.text.length) agreed = agreed.replace(/[\s\p{P}]+$/u, '')
    const extended = extend(row.shown, agreed)
    if (extended !== null) row.shown = extended
    else if (agreed.length > row.shown.length) row.shown = agreed
  }

  display(row: Row): Display {
    if (row.settled) return { stable: row.text, unstable: '', more: false }
    if (this.mode === 'all') return { stable: row.text.slice(0, row.stableLen), unstable: row.text.slice(row.stableLen), more: false }
    if (this.mode === 'none') return { stable: '', unstable: '', more: true }
    return { stable: row.shown, unstable: '', more: true }
  }

  settled(event: SettledEvent): void {
    const row = this.row(event.phrase_id, event.lang)
    row.lang = event.lang
    row.text = event.text
    row.stableLen = event.text.length
    row.settled = true
    if (!event.text) {
      // 空の確定（雑音だった）は行ごと消す
      this.rows = this.rows.filter((r) => r !== row)
      this.byPhrase.delete(row.phraseId)
    }
  }

  translation(event: TranslationEvent): void {
    // 文が複数のフレーズにまたがるときは、最後のフレーズの行に付ける
    const ids = event.phrase_ids ?? []
    const target =
      [...ids].reverse().map((id) => this.byPhrase.get(id)).find((r) => r !== undefined) ??
      [...this.rows].reverse().find((r) => r.settled)
    target?.translations.push(event.tgt)
  }

  clear(): void {
    this.rows = []
    this.byPhrase.clear()
  }
}
