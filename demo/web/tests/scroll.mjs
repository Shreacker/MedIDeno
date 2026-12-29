import { readdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const [dir, shots, url] = process.argv.slice(2)
const browser = await chromium.launch({ channel: 'msedge', ignoreDefaultArgs: ['--hide-scrollbars'] })
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name)
  if (!ok) process.exitCode = 1
}
for (const colorScheme of ['light', 'dark']) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, colorScheme })
  const errors = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto(url)
  await page.getByTestId('files').setInputFiles(readdirSync(dir).slice(0, 160).map((f) => `${dir}/${f}`))
  const stack = page.getByRole('listbox')
  await stack.waitFor()
  const bar = await stack.evaluate((e) => {
    const r = e.getBoundingClientRect()
    return { height: e.offsetHeight - e.clientHeight - 6, y: r.top + 3 + e.clientHeight + 11, x: r.left + r.width / 2, left: e.scrollLeft }
  })
  check(`${colorScheme}: scrollbar is 22 px (${bar.height})`, bar.height === 22)
  await page.mouse.move(bar.x, bar.y - 80)
  await page.waitForTimeout(200)
  check(`${colorScheme}: boxes still pop`, (await page.locator('.slice--pop').count()) === 1)
  await page.screenshot({ path: `${shots}/scroll-${colorScheme}.png` })
  await page.mouse.move(bar.x, bar.y)
  await page.mouse.down()
  await page.mouse.move(bar.x + 200, bar.y, { steps: 5 })
  const popped = await page.locator('.slice--pop').count()
  await page.mouse.up()
  const left = await stack.evaluate((e) => e.scrollLeft)
  check(`${colorScheme}: dragging scrolls ${Math.round(bar.left)} to ${Math.round(left)} without popping a slice`, left > bar.left + 100 && popped === 0)
  check(`${colorScheme}: scrollbar click predicts nothing`, (await page.locator('.bench').count()) === 0)
  await page.mouse.move(5, 300)
  const wide = await page.evaluate(() => innerWidth - document.documentElement.clientWidth)
  await page.mouse.move(1280 - 9, 100)
  await page.mouse.down()
  await page.mouse.move(1280 - 9, 250, { steps: 5 })
  await page.screenshot({ path: `${shots}/page-drag-${colorScheme}.png` })
  await page.mouse.up()
  check(`${colorScheme}: page scrollbar is ${wide} px and drags`, wide === 22 && (await page.evaluate(() => scrollY)) > 50)
  await page.evaluate(() => scrollTo({ top: 0, behavior: 'instant' }))
  const cursors = await page.evaluate(() => [...new Set(['body', 'h1', '.btn', '.stack', '.slice', '.toggle input', '.nav__logo', '.badge'].map((q) => getComputedStyle(document.querySelector(q)).cursor))])
  const want = await page.evaluate(() => Math.round(parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--cursor-size'))))
  const size = await page.evaluate(async (c) => {
    const img = new Image()
    img.src = c.match(/url\("(.*?)"\)/)[1]
    await img.decode()
    return `${img.width}x${img.height}`
  }, cursors[0])
  check(`${colorScheme}: one square cursor everywhere (${size})`, cursors.length === 1 && size === `${want}x${want}`)
  check(`${colorScheme}: no page errors ${errors}`, !errors.length)
  await page.close()
}
await browser.close()
