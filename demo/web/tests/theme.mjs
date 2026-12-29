import { mkdirSync, readdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const [dir, shots, url] = process.argv.slice(2)
mkdirSync(shots, { recursive: true })
const files = readdirSync(dir).slice(0, 60).map((f) => `${dir}/${f}`)
const browser = await chromium.launch({ channel: 'msedge' })
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name)
  if (!ok) process.exitCode = 1
}
const theme = (p) => p.evaluate(() => document.documentElement.dataset.theme)
const lowContrast = (p) => p.evaluate(() => {
  const rgb = (s) => s.match(/[\d.]+/g).map(Number)
  const lum = (c) => c.slice(0, 3).map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0)
  const bad = []
  for (const el of document.querySelectorAll('body *')) {
    if (el.closest('option') || ![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue
    let b = el
    while (b && (rgb(getComputedStyle(b).backgroundColor)[3] ?? 1) === 0) b = b.parentElement
    const [x, y] = [lum(rgb(getComputedStyle(el).color)), lum(rgb(getComputedStyle(b ?? document.documentElement).backgroundColor))]
    const r = (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)
    if (r < 4.5) bad.push(`${el.className || el.tagName}: ${r.toFixed(1)}`)
  }
  return [...new Set(bad)]
})

const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, colorScheme: 'light' })
const errors = []
page.on('pageerror', (e) => errors.push(e.message))
await page.goto(url)
await page.getByText('Model ready').waitFor()
check('follows a light system', (await theme(page)) === 'light')
await page.getByTestId('files').setInputFiles(files)
await page.getByRole('listbox').click()
await page.locator('.scores').waitFor({ timeout: 40_000 })
await page.evaluate(() => scrollTo(0, 0))
let bad = await lowContrast(page)
check(`light contrast ${bad}`, !bad.length)
await page.screenshot({ path: `${shots}/light.png` })
await page.evaluate(() => { window.replayed = 0; document.addEventListener('animationstart', (e) => e.animationName === 'put-back' && window.replayed++) })
await page.getByRole('switch').click()
await page.waitForFunction(() => document.getAnimations().some((a) => a.effect.pseudoElement === '::view-transition-new(root)'))
await page.evaluate(() => document.getAnimations().filter((a) => a.effect.pseudoElement === '::view-transition-new(root)').forEach((a) => { a.pause(); a.currentTime = 330 }))
await page.screenshot({ path: `${shots}/spread.png` })
await page.evaluate(() => document.getAnimations().forEach((a) => a.effect.pseudoElement === '::view-transition-new(root)' && a.finish()))
await page.waitForTimeout(300)
check('switches to dark and keeps the result', (await theme(page)) === 'dark' && (await page.locator('.scores').count()) === 1)
check('stack does not replay its animation', (await page.evaluate(() => window.replayed)) === 0)
await page.screenshot({ path: `${shots}/dark.png` })
bad = await lowContrast(page)
check(`dark contrast ${bad}`, !bad.length)
await page.screenshot({ path: `${shots}/dark-full.png`, fullPage: true })
await page.reload()
check('choice survives reload', (await theme(page)) === 'dark' && (await page.getByRole('switch').isChecked()))
await page.getByRole('switch').focus()
await page.keyboard.press('Space')
await page.waitForTimeout(900)
check('keyboard toggles', (await theme(page)) === 'light')

const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, colorScheme: 'dark', reducedMotion: 'reduce' })
await phone.goto(url)
check('follows a dark system', (await theme(phone)) === 'dark')
check('fits a phone', await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
await phone.screenshot({ path: `${shots}/phone.png` })
await phone.getByRole('switch').click()
check('reduced motion switches at once', (await theme(phone)) === 'light')
check(`no page errors ${errors}`, !errors.length)
await browser.close()
