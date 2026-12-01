import { readFileSync, readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Marked, Renderer } from 'marked'
import type { Plugin } from 'vite'

const repository = fileURLToPath(new URL('../', import.meta.url))

function readEvidence() {
  const assets = new Map<string, Uint8Array | string>()
  const renderer = new Renderer()
  renderer.link = function (link) {
    const href = link.href.replace(/^(?![a-z]+:)([^#?]+)\.md(?=$|[#?])/i, '$1.html')
    return Renderer.prototype.link.call(this, { ...link, href })
  }
  const marked = new Marked({ renderer })
  for (const file of readdirSync(resolve(repository, 'docs')).filter(name => name.endsWith('.md'))) {
    const body = marked.parse(readFileSync(resolve(repository, 'docs', file), 'utf8'), { async: false })
    const html = body.replace(/<h([1-6])>([^<]+)<\/h\1>/g, (_, level: string, title: string) =>
      `<h${level} id="${title.toLowerCase().replace(/[^a-z0-9 -]/g, '').replace(/ +/g, '-')}">${title}</h${level}>`)
    assets.set(`docs/${file.replace(/\.md$/, '.html')}`, `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoopLab · ${file.replace(/\.md$/, '')}</title>
<style>
:root{color:#26251f;background:#f7f5ef;font:1rem/1.65 system-ui,sans-serif;color-scheme:light}
body{max-width:54rem;margin:auto;padding:1.5rem clamp(1rem,5vw,4rem) 4rem}
header{border-bottom:1px solid #cec9bc;padding-bottom:1rem}
h1,h2,h3{line-height:1.16;font-family:Georgia,serif;font-weight:400}
h1{font-size:clamp(2.25rem,7vw,3.5rem)}h2{font-size:2rem;margin-top:2.5rem}
a{color:#245b4a;text-underline-offset:.2em;overflow-wrap:anywhere}
pre,.report-table{overflow:auto}pre{padding:1rem;background:#eeebe2}
table{border-collapse:collapse;width:100%;min-width:34rem}
td,th{padding:.55rem .65rem;border-bottom:1px solid #cec9bc;text-align:left}
</style></head><body><header><a href="../#sources">LoopLab research reports</a></header>
<main>${html.replace(/<table>/g, '<div class="report-table" tabindex="0" role="region" aria-label="Scrollable results table"><table>').replace(/<\/table>/g, '</table></div>')}</main></body></html>`)
  }
  for (const directory of ['results', 'results/phase2-m5']) {
    for (const file of readdirSync(resolve(repository, directory))) {
      if (/\.(json|parquet)$/.test(file)) {
        const path = `${directory}/${file}`
        assets.set(path, readFileSync(resolve(repository, path)))
      }
    }
  }
  return assets
}

export function researchEvidence(): Plugin {
  return {
    name: 'looplab-research-evidence',
    configureServer(server) {
      const assets = readEvidence()
      server.middlewares.use((request, response, next) => {
        const path = request.url?.split('?')[0].slice(1) ?? ''
        const asset = assets.get(path)
        if (asset === undefined) return next()
        response.setHeader('Content-Type', path.endsWith('.html') ? 'text/html; charset=utf-8'
          : path.endsWith('.json') ? 'application/json' : 'application/octet-stream')
        response.end(asset)
      })
    },
    generateBundle() {
      for (const [fileName, source] of readEvidence()) this.emitFile({ type: 'asset', fileName, source })
    },
  }
}
