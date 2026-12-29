import { chromium } from 'playwright-core'

const [file, url, gap = '300'] = process.argv.slice(2)
const browser = await chromium.launch({ channel: 'msedge' })
const page = await browser.newPage()
const t = Date.now()
const log = (...a) => console.log(((Date.now() - t) / 1000).toFixed(1), ...a)
page.on('response', (r) => /join|cancel|data\?|reset/.test(r.url()) && log(r.status(), r.url().split('/').pop().slice(0, 30)))
page.on('requestfailed', (r) => log('failed', r.url().split('/').pop().slice(0, 30), r.failure().errorText))
await page.goto(url)
await page.getByText('Model ready').waitFor({ timeout: 40_000 })
await page.getByTestId('files').setInputFiles(file)
await page.waitForTimeout(Number(gap))
log('switch')
await page.getByTestId('files').setInputFiles(file)
const end = await Promise.race([
  page.locator('.scores').waitFor({ timeout: 40_000 }).then(() => 'scores', () => 'STUCK'),
  page.getByRole('alert').waitFor({ timeout: 41_000 }).then(() => 'alert', () => 'STUCK'),
])
log(end, (await page.locator('.bench__report').innerText()).replace(/\s+/g, ' ').slice(0, 300))
if (end !== 'scores') process.exitCode = 1
await browser.close()
