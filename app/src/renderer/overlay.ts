// 常に最前面の字幕ウィンドウ。メインウィンドウから直近2行を受け取って出すだけ。
import type { OverlayLine } from '../shared/api'

function render(lines: OverlayLine[]): void {
  document.getElementById('lines')!.replaceChildren(
    ...lines.map((line) => {
      const element = document.createElement('div')
      element.className = `line ${line.lang ?? 'unknown'}${line.pending ? ' pending' : ''}`
      const dot = document.createElement('i')
      dot.className = 'dot' // 話した言語の色（メインの画面と同じ）
      const src = document.createElement('div')
      src.className = 'src'
      src.textContent = line.text
      element.append(dot, src)
      if (line.translation) {
        const tgt = document.createElement('div')
        tgt.className = 'tgt'
        tgt.textContent = line.translation
        element.append(tgt)
      }
      return element
    }),
  )
}

window.jaen.onOverlayLines(render)
window.jaen.onOverlayStyle((style) => {
  document.body.style.setProperty('--alpha', String(style.opacity))
  document.body.style.setProperty('--size', `${style.fontSize}px`)
})
