import { describe, expect, it } from 'vitest'
import { Subtitles } from '../src/renderer/subtitles'
import { parsePcm16Mono16k } from '../src/renderer/wav'

describe('Subtitles', () => {
  it('replaces pending text with the settled text and attaches translations to the last phrase', () => {
    const subs = new Subtitles()
    subs.pending({ type: 'pending', phrase_id: 0, lang: 'ja', text: 'こんにち', stable_len: 3 })
    subs.settled({ type: 'settled', phrase_id: 0, lang: 'ja', text: 'こんにちは、' })
    subs.pending({ type: 'pending', phrase_id: 0, lang: 'ja', text: '遅れて届いた途中', stable_len: 0 })
    subs.settled({ type: 'settled', phrase_id: 1, lang: 'ja', text: '元気です。' })
    subs.translation({ type: 'translation', sentence_id: 0, src_lang: 'ja', src: 'こんにちは、元気です。', tgt: 'Hello, I am fine.', phrase_ids: [0, 1] })
    expect(subs.rows.map((r) => [r.text, r.settled, r.translations])).toEqual([
      ['こんにちは、', true, []],
      ['元気です。', true, ['Hello, I am fine.']],
    ])
  })

  it('drops a phrase that settles empty', () => {
    const subs = new Subtitles()
    subs.pending({ type: 'pending', phrase_id: 3, lang: 'en', text: 'uh', stable_len: 0 })
    subs.settled({ type: 'settled', phrase_id: 3, lang: 'en', text: '' })
    expect(subs.rows).toEqual([])
  })
})

describe('Subtitles: pending display', () => {
  const pending = (subs: Subtitles, text: string, lang = 'ja', id = 0) =>
    subs.pending({ type: 'pending', phrase_id: id, lang, text, stable_len: 0 })
  const shown = (subs: Subtitles, id = 0) => subs.display(subs.rows.find((r) => r.phraseId === id)!)

  it('stable: shows only what two reads agree on, and only appends', () => {
    const subs = new Subtitles()
    pending(subs, '警察によると')
    expect(shown(subs).stable).toBe('') // 1回だけでは出さない
    pending(subs, '警察によるとその遺体は')
    expect(shown(subs).stable).toBe('警察によると')
    pending(subs, '警察によるとその遺体は1日ほど')
    expect(shown(subs).stable).toBe('警察によるとその遺体は')
    pending(subs, '警察によると、その遺体は一日ほど前から')
    expect(shown(subs).stable).toBe('警察によるとその遺体は') // 読点だけの違いでは書き換えず、「1日」と「一日」は出さない
    pending(subs, '警察によると、その遺体は一日ほど前からそこに')
    expect(shown(subs).stable).toBe('警察によるとその遺体は一日ほど前から')
    subs.settled({ type: 'settled', phrase_id: 0, lang: 'ja', text: '警察によると、その遺体は一日ほど前からそこにあったという。' })
    expect(shown(subs)).toEqual({ stable: '警察によると、その遺体は一日ほど前からそこにあったという。', unstable: '', more: false })
  })

  it('stable: does not show a half word or the punctuation at the end of the audio', () => {
    const subs = new Subtitles()
    pending(subs, 'the Japanese favor', 'en')
    pending(subs, 'The Japanese favorite.', 'en')
    expect(shown(subs).stable).toBe('') // "the" と "The" の違いで、共通する先頭がない
    pending(subs, 'The Japanese favorite.', 'en')
    expect(shown(subs).stable).toBe('The Japanese favorite')
    pending(subs, 'The Japanese favorite dishes', 'en')
    pending(subs, 'the Japanese favorite dishes are', 'en')
    expect(shown(subs).stable).toBe('The Japanese favorite') // 大文字小文字だけの違いでは書き換えない
  })

  it('stable: does not double the punctuation or space where the new part is joined', () => {
    const subs = new Subtitles()
    pending(subs, '警察によれば、写真')
    pending(subs, '警察によれば、写')
    expect(shown(subs).stable).toBe('警察によれば、写')
    pending(subs, '警察によれば写真家を')
    pending(subs, '警察によれば写真家をはねた')
    expect(shown(subs).stable).toBe('警察によれば、写真家を')
    const en = new Subtitles()
    pending(en, 'Saltwater crocodiles do', 'en')
    pending(en, 'Saltwater crocodiles dot', 'en')
    expect(shown(en).stable).toBe('Saltwater crocodiles ')
    pending(en, 'Saltwater crocodiles do not actively', 'en')
    expect(shown(en).stable).toBe('Saltwater crocodiles do')
  })

  it('stable: starts over when the language changes', () => {
    const subs = new Subtitles()
    pending(subs, 'Okay, is that', 'en')
    pending(subs, 'Okay, is that in your', 'en')
    expect(shown(subs).stable).toBe('Okay, is that')
    pending(subs, '警察に', 'ja')
    expect(shown(subs)).toEqual({ stable: '', unstable: '', more: true })
  })

  it('all and none', () => {
    const subs = new Subtitles(200, 'all')
    subs.pending({ type: 'pending', phrase_id: 0, lang: 'ja', text: 'こんにちは', stable_len: 3 })
    expect(shown(subs)).toEqual({ stable: 'こんに', unstable: 'ちは', more: false })
    subs.mode = 'none'
    expect(shown(subs)).toEqual({ stable: '', unstable: '', more: true })
  })
})

describe('parsePcm16Mono16k', () => {
  function wav(rate: number, channels: number, samples: number[]): ArrayBuffer {
    const data = new Int16Array(samples)
    const buffer = new ArrayBuffer(44 + data.byteLength)
    const view = new DataView(buffer)
    const tag = (o: number, s: string) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)))
    tag(0, 'RIFF'); view.setUint32(4, 36 + data.byteLength, true); tag(8, 'WAVE')
    tag(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, channels, true)
    view.setUint32(24, rate, true); view.setUint32(28, rate * channels * 2, true); view.setUint16(32, channels * 2, true)
    view.setUint16(34, 16, true); tag(36, 'data'); view.setUint32(40, data.byteLength, true)
    new Int16Array(buffer, 44).set(data)
    return buffer
  }

  it('reads 16 kHz mono PCM16 as is', () => {
    expect([...parsePcm16Mono16k(wav(16000, 1, [1, -2, 32767]))!]).toEqual([1, -2, 32767])
  })

  it('returns null for other formats (they go through Web Audio)', () => {
    expect(parsePcm16Mono16k(wav(48000, 1, [1, 2]))).toBeNull()
    expect(parsePcm16Mono16k(wav(16000, 2, [1, 2]))).toBeNull()
  })
})
