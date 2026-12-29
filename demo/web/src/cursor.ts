const MAX = 128

function apply() {
  const root = document.documentElement
  const px = (name: string) => parseFloat(getComputedStyle(root).getPropertyValue(name))
  const size = Math.min(MAX, Math.max(4, Math.round(px('--cursor-size') || 20)))
  const border = Math.min(size / 2, px('--cursor-border') || 0)
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${size}" height="${size}">` +
    `<rect x="${border / 2}" y="${border / 2}" width="${size - border}" height="${size - border}" fill="#fffef9" stroke="#000000" stroke-width="${border}"/></svg>`
  const centre = Math.floor(size / 2)
  root.style.setProperty('--cursor', `url("data:image/svg+xml,${encodeURIComponent(svg)}") ${centre} ${centre}, auto`)
}

export function startSquareCursor() {
  apply()
  addEventListener('load', apply)
  import.meta.hot?.on('vite:afterUpdate', apply)
}
