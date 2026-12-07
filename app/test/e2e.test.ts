import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { padWav } from '../src/main/e2e'

function wav(rate: number, channels: number, bits: number, samples: number[]): Buffer {
  const data = Buffer.alloc(samples.length * 2)
  samples.forEach((s, i) => data.writeInt16LE(s, i * 2))
  const header = Buffer.alloc(44)
  header.write('RIFF', 0, 'ascii')
  header.writeUInt32LE(36 + data.length, 4)
  header.write('WAVE', 8, 'ascii')
  header.write('fmt ', 12, 'ascii')
  header.writeUInt32LE(16, 16)
  header.writeUInt16LE(1, 20)
  header.writeUInt16LE(channels, 22)
  header.writeUInt32LE(rate, 24)
  header.writeUInt32LE(rate * channels * (bits / 8), 28)
  header.writeUInt16LE(channels * (bits / 8), 32)
  header.writeUInt16LE(bits, 34)
  header.write('data', 36, 'ascii')
  header.writeUInt32LE(data.length, 40)
  return Buffer.concat([header, data])
}

describe('padWav', () => {
  it('adds 1 s of silence before and 2 s after, keeping the samples', () => {
    const dir = mkdtempSync(join(tmpdir(), 'pad-'))
    writeFileSync(join(dir, 'in.wav'), wav(16000, 1, 16, [1, -2, 32767]))
    const { seconds } = padWav(join(dir, 'in.wav'), join(dir, 'out.wav'))
    const out = readFileSync(join(dir, 'out.wav'))
    expect(out.readUInt32LE(24)).toBe(16000)
    expect(out.readUInt32LE(40)).toBe((16000 + 3 + 32000) * 2)
    expect(seconds).toBeCloseTo(3 + 3 / 16000)
    const body = out.subarray(44)
    expect(body.readInt16LE(16000 * 2 - 2)).toBe(0)
    expect([0, 1, 2].map((i) => body.readInt16LE((16000 + i) * 2))).toEqual([1, -2, 32767])
    expect(body.readInt16LE(body.length - 2)).toBe(0)
  })

  it('rejects WAVs that are not 16 bit PCM', () => {
    const dir = mkdtempSync(join(tmpdir(), 'pad-'))
    const eight = wav(16000, 1, 16, [1, 2])
    eight.writeUInt16LE(8, 34)
    writeFileSync(join(dir, 'in.wav'), eight)
    expect(() => padWav(join(dir, 'in.wav'), join(dir, 'out.wav'))).toThrow(/16 bit/)
  })
})
