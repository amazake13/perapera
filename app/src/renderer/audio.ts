// 入力元：マイク（getUserMedia）、システム音声（getDisplayMedia の loopback）、WAV ファイル（実時間で流す）。
// どれも 16 kHz mono の Int16 を 20 ms ずつ onFrame に渡す。
import { decodeTo16k, RATE } from './wav'

export type SourceKind = 'mic' | 'system' | 'wav'

export interface SourceHandlers {
  onFrame: (pcm: ArrayBuffer) => void
  onLevel: (rms: number) => void
  onEnded: (reason: string | null) => void // null は正常に終わった（WAV の最後まで流した）
}

const FRAME = RATE / 50

export interface RunningSource {
  stop(): void
}

function level(pcm: Int16Array): number {
  let sum = 0
  for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i]
  return Math.sqrt(sum / pcm.length) / 32768
}

async function streamSource(stream: MediaStream, handlers: SourceHandlers, label: string): Promise<RunningSource> {
  const track = stream.getAudioTracks()[0]
  if (!track) {
    stream.getTracks().forEach((t) => t.stop())
    throw new Error(`${label}に音声トラックがありません`)
  }
  if (track.readyState === 'ended') {
    stream.getTracks().forEach((t) => t.stop())
    throw new Error(
      `${label}の音声トラックが最初から終わっています。macOS では「システム設定 > プライバシーとセキュリティ > ` +
        '画面とシステムオーディオの録音」で、起動したアプリ（開発中はターミナル）に許可が要ります',
    )
  }
  const context = new AudioContext({ sampleRate: RATE, latencyHint: 'interactive' })
  await context.audioWorklet.addModule('worklet.js')
  const source = context.createMediaStreamSource(new MediaStream([track]))
  const framer = new AudioWorkletNode(context, 'pcm-framer')
  const mute = context.createGain()
  mute.gain.value = 0
  source.connect(framer)
  framer.connect(mute)
  mute.connect(context.destination) // 出力につながないと処理されないことがあるので、音量 0 でつなぐ
  framer.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
    handlers.onFrame(event.data)
    handlers.onLevel(level(new Int16Array(event.data)))
  }
  let stopped = false
  track.addEventListener('ended', () => {
    if (!stopped) handlers.onEnded(`${label}の入力が終わりました`)
  })
  return {
    stop() {
      stopped = true
      framer.port.onmessage = null
      stream.getTracks().forEach((t) => t.stop())
      void context.close()
    },
  }
}

export async function startMic(deviceId: string | undefined, handlers: SourceHandlers): Promise<RunningSource> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      // ASR に渡すので、ブラウザの音声処理は切る（エコー除去などで声が欠けることがある）
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  })
  return streamSource(stream, handlers, 'マイク')
}

export async function startSystem(handlers: SourceHandlers): Promise<RunningSource> {
  // 映像は要らないが、getDisplayMedia は映像なしでは呼べない。映像のトラックは止めずに使わない
  const stream = await navigator.mediaDevices.getDisplayMedia({ audio: true, video: { width: 320, height: 240, frameRate: 1 } })
  stream.getVideoTracks().forEach((t) => (t.enabled = false))
  return streamSource(stream, handlers, 'システム音声')
}

export async function startWav(file: File, handlers: SourceHandlers): Promise<RunningSource> {
  const pcm = await decodeTo16k(await file.arrayBuffer())
  let index = 0
  let timer: number | null = null
  const started = performance.now()
  const tick = () => {
    // 実時間に合わせて、遅れたぶんはまとめて送る
    const due = Math.min(pcm.length, Math.floor(((performance.now() - started) / 1000) * RATE))
    while (index + FRAME <= due || (due === pcm.length && index < pcm.length)) {
      const frame = pcm.slice(index, Math.min(index + FRAME, pcm.length))
      index += frame.length
      handlers.onFrame(frame.buffer)
      handlers.onLevel(level(frame))
    }
    if (index >= pcm.length) {
      timer = null
      handlers.onEnded(null)
      return
    }
    timer = window.setTimeout(tick, 10)
  }
  tick()
  return {
    stop() {
      if (timer !== null) window.clearTimeout(timer)
      timer = null
    },
  }
}

export async function listMicrophones(): Promise<MediaDeviceInfo[]> {
  const devices = await navigator.mediaDevices.enumerateDevices()
  return devices.filter((d) => d.kind === 'audioinput')
}
