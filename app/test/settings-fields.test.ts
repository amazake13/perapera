import { describe, expect, it } from 'vitest'
import { comboError, PRESETS } from '../src/renderer/settings-fields'

const defaults: Record<string, unknown> = {
  lid: 'ecapa', lang: 'ja', 'asr.ja': 'haas', 'asr.en': 'parakeet', 'asr.nemotron.mode': 'reread', 'pending.source': 'reread',
}
const getter = (values: Record<string, unknown>) => (key: string) => ({ ...defaults, ...values })[key]

describe('comboError', () => {
  it('accepts every preset', () => {
    for (const preset of PRESETS) expect(comboError(getter(preset.values))).toBeNull()
  })

  it('rejects nemotron_native unless the streamed models are native Nemotron', () => {
    expect(comboError(getter({ 'asr.en': 'nemotron', 'pending.source': 'nemotron_native' }))).toMatch(/nemotron_native/)
    expect(comboError(getter({ 'asr.ja': 'nemotron', 'asr.en': 'nemotron', 'pending.source': 'nemotron_native' }))).toMatch(/native/)
    expect(comboError(getter({ lid: 'none', lang: 'en', 'asr.en': 'nemotron', 'asr.nemotron.mode': 'native', 'pending.source': 'nemotron_native' }))).toBeNull()
    expect(comboError(getter({ lid: 'nemotron_tag', 'asr.nemotron.mode': 'native', 'pending.source': 'nemotron_native' }))).toBeNull()
  })
})
