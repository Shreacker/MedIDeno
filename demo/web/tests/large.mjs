import { readdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const [dir, url] = process.argv.slice(2)
const files = readdirSync(dir).map((f) => `${dir}/${f}`)
const browser = await chromium.launch({ channel: 'msedge' })
const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
page.on('crash', () => { console.log('FAIL tab crashed'); process.exit(1) })
const cdp = await page.context().newCDPSession(page)
const memory = async (label) => {
  await cdp.send('HeapProfiler.collectGarbage')
  const { usedSize, backingStorageSize = 0 } = await cdp.send('Runtime.getHeapUsage')
  console.log(label, `heap ${(usedSize / 1e6).toFixed(0)} MB, buffers ${(backingStorageSize / 1e6).toFixed(0)} MB`)
}
await page.goto(url)
for (let round = 1; round <= 3; round++) {
  const t = Date.now()
  await page.getByTestId('files').setInputFiles(files)
  await page.getByText(/^Reading/).waitFor({ timeout: 5000 }).catch(() => {})
  await page.getByText('Drop a DICOM file').waitFor({ timeout: 30_000 })
  await page.getByRole('listbox').waitFor()
  console.log(`round ${round}: ${files.length} files in ${Date.now() - t} ms, ${await page.locator('.slice').count()} cards drawn`)
  const box = await page.getByRole('listbox').boundingBox()
  for (let x = 10; x < box.width; x += 20) await page.mouse.move(box.x + x, box.y + 100)
  await memory(`round ${round}:`)
}
await browser.close()
