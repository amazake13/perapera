// WAV を 16 kHz mono の Int16 にする。16 kHz・mono・16 bit PCM ならそのまま（ターミナル版と同じサンプル列）、
// それ以外は Web Audio でデコードして OfflineAudioContext で 16 kHz mono に変換する。

export const RATE = 16000

export function parsePcm16Mono16k(buffer: ArrayBuffer): Int16Array | null {
  const view = new DataView(buffer)
  const tag = (offset: number) => String.fromCharCode(...new Uint8Array(buffer, offset, 4))
  if (buffer.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') return null
  let offset = 12
  let format: { audioFormat: number; channels: number; rate: number; bits: number } | null = null
  while (offset + 8 <= buffer.byteLength) {
    const id = tag(offset)
    const size = view.getUint32(offset + 4, true)
    const body = offset + 8
    if (id === 'fmt ') {
      format = {
        audioFormat: view.getUint16(body, true),
        channels: view.getUint16(body + 2, true),
        rate: view.getUint32(body + 4, true),
        bits: view.getUint16(body + 14, true),
      }
    } else if (id === 'data') {
      if (!format || format.audioFormat !== 1 || format.channels !== 1 || format.rate !== RATE || format.bits !== 16) {
        return null
      }
      const length = Math.min(size, buffer.byteLength - body) >> 1
      return new Int16Array(buffer.slice(body, body + length * 2))
    }
    offset = body + size + (size & 1)
  }
  return null
}

export async function decodeTo16k(buffer: ArrayBuffer): Promise<Int16Array> {
  const direct = parsePcm16Mono16k(buffer)
  if (direct) return direct
  const decoded = await new AudioContext().decodeAudioData(buffer.slice(0))
  const length = Math.ceil(decoded.duration * RATE)
  const offline = new OfflineAudioContext(1, length, RATE)
  const source = offline.createBufferSource()
  source.buffer = decoded
  source.connect(offline.destination)
  source.start()
  const rendered = (await offline.startRendering()).getChannelData(0)
  const out = new Int16Array(rendered.length)
  for (let i = 0; i < rendered.length; i++) out[i] = Math.round(Math.max(-1, Math.min(1, rendered[i])) * 32767)
  return out
}
