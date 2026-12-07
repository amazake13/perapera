import { describe, expect, it } from 'vitest'
import { blocks } from '../src/renderer/conversation'
import { Subtitles } from '../src/renderer/subtitles'

function conversation(): Subtitles {
  const subs = new Subtitles(200, 'all')
  subs.settled({ type: 'settled', phrase_id: 0, lang: 'ja', text: 'こんにちは、' })
  subs.settled({ type: 'settled', phrase_id: 1, lang: 'ja', text: '元気です。' })
  subs.translation({ type: 'translation', sentence_id: 0, src_lang: 'ja', src: '', tgt: 'Hello, I am fine.', phrase_ids: [0, 1] })
  subs.settled({ type: 'settled', phrase_id: 2, lang: 'en', text: 'Good to hear.' })
  subs.translation({ type: 'translation', sentence_id: 1, src_lang: 'en', src: '', tgt: 'よかった。', phrase_ids: [2] })
  subs.settled({ type: 'settled', phrase_id: 3, lang: 'en', text: 'Shall we start?' })
  subs.pending({ type: 'pending', phrase_id: 4, lang: 'en', text: 'I have', stable_len: 2 })
  return subs
}

describe('blocks', () => {
  it('puts the phrases of one sentence together with its translation', () => {
    const subs = conversation()
    const out = blocks(subs.rows, (row) => subs.display(row), true)
    expect(out.map((b) => [b.lang, b.text, b.tail, b.live, b.translation])).toEqual([
      ['ja', 'こんにちは、元気です。', '', false, 'Hello, I am fine.'],
      ['en', 'Good to hear.', '', false, 'よかった。'],
      // 訳を待っている文と、いま話している途中のフレーズ（英語は空白でつなぐ）
      ['en', 'Shall we start? I ', 'have', true, null],
    ])
  })

  it('keeps one block per phrase when there is no translation', () => {
    const subs = conversation()
    expect(blocks(subs.rows, (row) => subs.display(row), false)).toHaveLength(5)
  })

  it('gives a phrase whose language is not known yet no lane', () => {
    const subs = new Subtitles(200, 'all')
    subs.pending({ type: 'pending', phrase_id: 0, lang: null, text: 'hm', stable_len: 0 })
    expect(blocks(subs.rows, (row) => subs.display(row), true)[0]).toMatchObject({ lang: null, live: true })
  })
})
