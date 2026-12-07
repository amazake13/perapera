// AudioWorklet：入力をモノラルにまとめ、20 ms（320 サンプル）ごとの Int16 にしてメインスレッドへ送る。
// AudioContext を sampleRate 16000 で作るので、デバイスのレートからの変換は Chromium のリサンプラーが行う。

declare const sampleRate: number
declare function registerProcessor(name: string, processor: unknown): void
declare class AudioWorkletProcessor {
  readonly port: MessagePort
}

class PcmFramer extends AudioWorkletProcessor {
  private readonly frame = Math.round(sampleRate * 0.02)
  private buffer = new Int16Array(this.frame)
  private filled = 0

  process(inputs: Float32Array[][]): boolean {
    const channels = inputs[0]
    if (!channels || channels.length === 0) return true
    const n = channels[0].length
    for (let i = 0; i < n; i++) {
      let sum = 0
      for (const channel of channels) sum += channel[i]
      const value = Math.max(-1, Math.min(1, sum / channels.length))
      this.buffer[this.filled++] = Math.round(value * 32767)
      if (this.filled === this.frame) {
        this.port.postMessage(this.buffer.buffer, [this.buffer.buffer])
        this.buffer = new Int16Array(this.frame)
        this.filled = 0
      }
    }
    return true
  }
}

registerProcessor('pcm-framer', PcmFramer)
