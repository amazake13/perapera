// 途中結果の出し方（renderer/subtitles.ts の PendingDisplay）ごとに、字幕がどれだけ書き換わるかを数える。
// サイドカーのイベントの記録（tools/ws_client.py --events-out）を、アプリと同じ Subtitles に流す。
//   npm run flicker -- <events.jsonl>...
import { readFileSync } from 'node:fs'
import { PendingDisplay, ServerEvent, Subtitles } from '../src/renderer/subtitles'

interface Stats {
  phrases: number
  changes: number // 出している文字が変わった回数
  rewrites: number // そのうち、もう出ていた文字（句読点・空白・大文字小文字を除いた中身）が変わった・消えた回数。確定で置き換わったときを含む
  erased: number // 書き換えで変わった・消えた文字の数（中身）
  cosmetic: number // 中身は続きのままで、句読点・空白・大文字小文字だけが変わった回数
  seenBeforeSettle: number // 確定の前に出ていた文字の割合（確定の文字数に対して。フレーズの平均）
  firstDelay: number[] // 最初の途中結果から、文字が出始めるまでの音声の秒数
}

// 句読点・空白を除き、小文字にする（subtitles.ts の IGNORED と同じ）
const content = (text: string) => text.replace(/[\s\p{P}]/gu, '').toLowerCase()

function shownText(subs: Subtitles, phraseId: number): string {
  const row = subs.rows.find((r) => r.phraseId === phraseId)
  if (!row) return ''
  const d = subs.display(row)
  return d.stable + d.unstable
}

function measure(events: ServerEvent[], mode: PendingDisplay): Stats {
  const subs = new Subtitles(100000, mode)
  const last = new Map<number, string>()
  const firstPending = new Map<number, number>()
  const firstShown = new Map<number, number>()
  const seen: number[] = []
  const stats: Stats = { phrases: 0, changes: 0, rewrites: 0, erased: 0, cosmetic: 0, seenBeforeSettle: 0, firstDelay: [] }
  for (const event of events) {
    if (event.type !== 'pending' && event.type !== 'settled') continue
    const id = event.phrase_id
    const before = last.get(id) ?? ''
    if (event.type === 'pending') {
      subs.pending(event)
      const audioEnd = (event as { audio_end?: number }).audio_end ?? 0
      if (!firstPending.has(id)) firstPending.set(id, audioEnd)
      if (!firstShown.has(id) && shownText(subs, id)) firstShown.set(id, audioEnd)
    } else {
      subs.settled(event)
      if (event.text) {
        stats.phrases++
        seen.push(Math.min(before.length, event.text.length) / event.text.length)
        if (firstShown.has(id)) stats.firstDelay.push(firstShown.get(id)! - firstPending.get(id)!)
      }
    }
    const after = event.type === 'settled' ? event.text : shownText(subs, id)
    if (after === before) continue
    stats.changes++
    const [b, a] = [content(before), content(after)]
    if (!a.startsWith(b)) {
      let i = 0
      while (i < b.length && b[i] === a[i]) i++
      stats.rewrites++
      stats.erased += b.length - i
    } else if (!after.startsWith(before)) {
      stats.cosmetic++
    }
    last.set(id, after)
  }
  stats.seenBeforeSettle = seen.reduce((a, b) => a + b, 0) / Math.max(seen.length, 1)
  return stats
}

const median = (values: number[]) => {
  if (!values.length) return NaN
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.floor(sorted.length / 2)]
}

console.log('| 記録 | 出し方 | フレーズ | 変化 | 書き換え | 消えた文字 | 句読点などだけ | 確定前に出ていた割合 | 出始めるまで（中央値） |')
console.log('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for (const file of process.argv.slice(2)) {
  const events = readFileSync(file, 'utf-8').split('\n').filter(Boolean).map((line) => JSON.parse(line) as ServerEvent)
  for (const mode of ['all', 'stable', 'none'] as PendingDisplay[]) {
    const s = measure(events, mode)
    const name = file.split('/').pop()
    console.log(
      `| ${name} | ${mode} | ${s.phrases} | ${s.changes} | ${s.rewrites} | ${s.erased} | ${s.cosmetic} | ` +
        `${(s.seenBeforeSettle * 100).toFixed(0)}% | ${mode === 'none' ? '—' : median(s.firstDelay).toFixed(2) + ' 秒'} |`,
    )
  }
}
