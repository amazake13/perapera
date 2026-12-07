// 通しのテスト（scripts/e2e.mjs）で、マイクとシステム音声の経路を疑似的に通すための道具。
//   mic：Chromium の偽のマイクに WAV を流させる（--disable-audio-input と
//        --use-file-for-fake-audio-capture=<WAV>%noloop。media/audio/fake_audio_input_stream.cc）。
//   system：隠した窓で WAV を鳴らし、その窓の音を getDisplayMedia の音声として渡す（Streams.audio に WebFrameMain）。
// どちらも、getUserMedia / getDisplayMedia から先（リサンプル・AudioWorklet・WebSocket）は本物と同じ経路を通る。
// OS の録音（CoreAudio・WASAPI・loopback）と、その許可は通らない。
import { BrowserWindow } from 'electron'
import { readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

export type E2eSource = 'wav' | 'mic' | 'system'

const LEAD_SECONDS = 1 // getUserMedia を開いてから AudioWorklet がつながるまでに流れた音は失われる
const TAIL_SECONDS = 2 // %noloop の偽のマイクは、終わったあと最後のバッファを出し続けるので、無音で終える

// 16 bit PCM の WAV の前後に無音を足して書き出す。戻り値は書き出したパスと全体の秒数
export function padWav(source: string, target: string): { path: string; seconds: number } {
  const input = readFileSync(source)
  if (input.toString('ascii', 0, 4) !== 'RIFF' || input.toString('ascii', 8, 12) !== 'WAVE') throw new Error(`${source} は WAV ではありません`)
  let fmt: Buffer | null = null
  let data: Buffer | null = null
  for (let offset = 12; offset + 8 <= input.length; ) {
    const id = input.toString('ascii', offset, offset + 4)
    const size = input.readUInt32LE(offset + 4)
    const body = input.subarray(offset + 8, offset + 8 + size)
    if (id === 'fmt ') fmt = body
    if (id === 'data') data = body
    offset += 8 + size + (size % 2)
  }
  if (!fmt || !data) throw new Error(`${source} に fmt か data がありません`)
  const format = fmt.readUInt16LE(0)
  const channels = fmt.readUInt16LE(2)
  const rate = fmt.readUInt32LE(4)
  const bits = fmt.readUInt16LE(14)
  if (format !== 1 || bits !== 16) throw new Error(`${source} は 16 bit PCM ではありません（format ${format}、${bits} bit）`)
  const frameBytes = channels * 2
  const lead = Buffer.alloc(Math.round(LEAD_SECONDS * rate) * frameBytes)
  const tail = Buffer.alloc(Math.round(TAIL_SECONDS * rate) * frameBytes)
  const body = Buffer.concat([lead, data.subarray(0, data.length - (data.length % frameBytes)), tail])
  const header = Buffer.alloc(44)
  header.write('RIFF', 0, 'ascii')
  header.writeUInt32LE(36 + body.length, 4)
  header.write('WAVE', 8, 'ascii')
  header.write('fmt ', 12, 'ascii')
  header.writeUInt32LE(16, 16)
  header.writeUInt16LE(1, 20)
  header.writeUInt16LE(channels, 22)
  header.writeUInt32LE(rate, 24)
  header.writeUInt32LE(rate * frameBytes, 28)
  header.writeUInt16LE(frameBytes, 32)
  header.writeUInt16LE(16, 34)
  header.write('data', 36, 'ascii')
  header.writeUInt32LE(body.length, 40)
  writeFileSync(target, Buffer.concat([header, body]))
  return { path: target, seconds: body.length / frameBytes / rate }
}

export function prepareAudio(wav: string): { path: string; seconds: number } {
  return padWav(wav, join(tmpdir(), `jaen-live-e2e-${process.pid}.wav`))
}

// 隠した窓に <audio> を置く。音はキャプチャに回り、スピーカーからは出ない（enableLocalEcho の既定は false）
export function createPlayer(audioPath: string): BrowserWindow {
  const html = join(tmpdir(), `jaen-live-e2e-${process.pid}.html`)
  writeFileSync(html, `<!doctype html><audio src="${pathToFileURL(audioPath).href}" preload="auto"></audio>`)
  const window = new BrowserWindow({
    show: false,
    webPreferences: { backgroundThrottling: false, autoplayPolicy: 'no-user-gesture-required', sandbox: true },
  })
  void window.loadFile(html)
  return window
}

export async function play(window: BrowserWindow): Promise<void> {
  await window.webContents.executeJavaScript('document.querySelector("audio").play()', true)
}
