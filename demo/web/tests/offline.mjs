import { chromium } from 'playwright-core'

const [file, url = 'http://127.0.0.1:4173'] = process.argv.slice(2)
const browser = await chromium.launch({ channel: 'msedge' })
const page = await browser.newPage()
let down = true
await page.route(/:7860/, (r) => (down ? r.abort() : r.continue()))
await page.goto(url)
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name)
  if (!ok) process.exitCode = 1
}
await page.getByTestId('files').setInputFiles(file)
await page.getByText('Queued.').waitFor({ timeout: 10_000 })
check('early prediction is queued while waking', await page.getByText('Model waking up').isVisible())
down = false
await page.locator('.scores').waitFor({ timeout: 45_000 })
check('queued prediction runs once the model is up', await page.getByText('Model ready').isVisible())
await browser.close()
