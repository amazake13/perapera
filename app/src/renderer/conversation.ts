// 会話の画面の1段（ブロック）：話した言葉（話した人の言語の列）と、その訳（もう一方の列）を横に並べる。
// 訳は文ごとに届き、文が複数のフレーズにまたがると最後のフレーズの行に付く（subtitles.ts）。そこで、同じ言語で
// 続くフレーズを、訳の付いた行までひとまとめにする。翻訳しないときは、フレーズごとに1段にする。
import { Display, Row } from './subtitles'

export type Lang = 'ja' | 'en'

export interface Block {
  key: number // 最初のフレーズの番号
  lang: Lang | null // null：言語がまだ決まっていない
  text: string // 確定した文字と、途中の落ち着いた文字
  tail: string // 途中のまだ変わりうる文字（薄く出す）
  more: boolean // まだ出していない続きがある
  live: boolean // 話している途中のフレーズを含む
  translation: string | null
}

const joiner = (lang: Lang | null) => (lang === 'en' ? ' ' : '')

function join(a: string, b: string, lang: Lang | null): string {
  return a && b ? a + joiner(lang) + b : a + b
}

export function blocks(rows: Row[], display: (row: Row) => Display, grouped: boolean): Block[] {
  const out: Block[] = []
  let open: Block | null = null
  for (const row of rows) {
    const lang = row.lang === 'ja' || row.lang === 'en' ? row.lang : null
    const shown = display(row)
    if (!open || open.lang !== lang || !grouped) {
      open = { key: row.phraseId, lang, text: '', tail: '', more: false, live: false, translation: null }
      out.push(open)
    }
    open.text = join(open.text, shown.stable, lang)
    open.tail = shown.unstable
    open.more = shown.more
    open.live ||= !row.settled
    if (row.translations.length) {
      // 訳は相手の言語：英語の訳なら空白でつなぐ
      open.translation = row.translations.join(joiner(lang === 'ja' ? 'en' : 'ja'))
      open = null
    }
  }
  return out
}

export function other(lang: Lang): Lang {
  return lang === 'ja' ? 'en' : 'ja'
}

// 訳の列に出す、いまの様子（その列の言語で）
export const NOTES = {
  speaking: { ja: '話しています…', en: 'Speaking...' },
  translating: { ja: '訳しています…', en: 'Translating...' },
  listening: { ja: '聞き取っています…', en: 'Listening...' },
} as const
