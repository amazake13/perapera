import { build } from 'esbuild'
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'

mkdirSync('dist', { recursive: true })

const node = { bundle: true, platform: 'node', format: 'cjs', target: 'node22', logLevel: 'warning', external: ['electron'] }
const browser = { bundle: true, platform: 'browser', target: 'chrome140', logLevel: 'warning' }

await Promise.all([
  build({ ...node, entryPoints: ['src/main/main.ts'], outfile: 'dist/main.js' }),
  build({ ...node, entryPoints: ['src/main/preload.ts'], outfile: 'dist/preload.js' }),
  build({ ...browser, format: 'iife', entryPoints: ['src/renderer/main.ts'], outfile: 'dist/renderer.js' }),
  build({ ...browser, format: 'iife', entryPoints: ['src/renderer/overlay.ts'], outfile: 'dist/overlay.js' }),
  // AudioWorklet は addModule で読むので、別ファイルにする
  build({ ...browser, format: 'esm', entryPoints: ['src/renderer/worklet.ts'], outfile: 'dist/worklet.js' }),
])
for (const name of ['index.html', 'overlay.html', 'styles.css']) {
  copyFileSync(`src/renderer/${name}`, `dist/${name}`)
}

// 字体：IBM Plex Sans JP（OFL-1.1。日本語と英語を同じ家族で組む）。@fontsource の CSS から woff2 だけを使い
// （文字の範囲ごとに分かれたファイル。使う範囲だけ読まれる）、太さは 400 と 600 だけ入れる
const FONT = 'node_modules/@fontsource/ibm-plex-sans-jp'
mkdirSync('dist/fonts', { recursive: true })
let css = ''
for (const weight of [400, 600]) {
  css += readFileSync(`${FONT}/${weight}.css`, 'utf-8').replace(/src: url\(\.\/files\/([^)]+\.woff2)\) format\('woff2'\), url\([^)]+\) format\('woff'\);/g, (_m, file) => {
    copyFileSync(`${FONT}/files/${file}`, `dist/fonts/${file}`)
    return `src: url(fonts/${file}) format('woff2');`
  })
}
if (/\.woff\)/.test(css)) throw new Error('fonts.css に woff が残った（@fontsource の CSS の形が変わった）')
writeFileSync('dist/fonts.css', css)
copyFileSync(`${FONT}/LICENSE`, 'dist/fonts/OFL.txt')
