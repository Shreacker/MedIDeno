import { SIZE } from './dicom'

export const WINDOWS = {
  'Soft tissue': [40, 400],
  Lung: [-600, 1500],
  Bone: [400, 1800],
  Full: [0, 2000],
} as const
export type WindowName = keyof typeof WINDOWS

export function toHu(packed: Uint16Array): Int16Array<ArrayBuffer> {
  return Int16Array.from(packed, (v) => Math.round((v / 65535) * 2000 - 1000))
}

export function draw(canvas: HTMLCanvasElement, hu: Int16Array, name: WindowName, size = SIZE) {
  const [level, width] = WINDOWS[name]
  const low = level - width / 2
  const step = SIZE / size
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d')!
  const img = ctx.createImageData(size, size)
  for (let y = 0, o = 0; y < size; y++)
    for (let x = 0; x < size; x++, o += 4) {
      let sum = 0
      for (let j = 0; j < step; j++) for (let i = 0; i < step; i++) sum += hu[(y * step + j) * SIZE + x * step + i]
      const v = ((sum / (step * step) - low) / width) * 255
      img.data[o] = img.data[o + 1] = img.data[o + 2] = v
      img.data[o + 3] = 255
    }
  ctx.putImageData(img, 0, 0)
}
