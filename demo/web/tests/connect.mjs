import { chromium } from 'playwright-core'

const [url, n = '8'] = process.argv.slice(2)
const browser = await chromium.launch({ channel: 'msedge' })
for (let i = 0; i < Number(n); i++) {
  const page = await (await browser.newContext()).newPage()
  const pending = new Set()
  page.on('console', (m) => console.log('     console', m.text().slice(0, 200)))
  page.on('pageerror', (e) => console.log('     error', e.message.slice(0, 200)))
  page.on('request', (r) => pending.add(r))
  for (const e of ['requestfinished', 'requestfailed']) page.on(e, (r) => pending.delete(r))
  const t = Date.now()
  await page.goto(url)
  const ok = await page.getByText('Model ready').waitFor({ timeout: 8000 }).then(() => true, () => false)
  console.log(ok ? 'ok  ' : 'SLOW', `${Date.now() - t} ms`, ok ? '' : [...pending].map((r) => r.url()).join(' '))
  if (!ok) process.exitCode = 1
  await page.close()
}
await browser.close()
