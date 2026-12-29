import { flushSync } from 'react-dom'

export type Theme = 'light' | 'dark'

const SPREAD_MS = 650

export const currentTheme = (): Theme => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')

export function switchTheme(next: Theme, from: Element, render: () => void) {
  const apply = () => {
    document.documentElement.dataset.theme = next
    flushSync(render)
  }
  try {
    localStorage.setItem('theme', next)
  } catch {}

  if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return apply()

  const { left, top, width, height } = from.getBoundingClientRect()
  const x = left + width / 2
  const y = top + height / 2
  const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
  document.startViewTransition(apply).ready.then(
    () =>
      document.documentElement.animate(
        { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
        { duration: SPREAD_MS, easing: 'ease-in-out', fill: 'both', pseudoElement: '::view-transition-new(root)' },
      ),
    () => {},
  )
}
