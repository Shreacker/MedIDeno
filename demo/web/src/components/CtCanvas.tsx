import { useLayoutEffect, useRef } from 'react'
import { draw, type WindowName } from '../image'

type Props = { hu: Int16Array; window: WindowName; size?: number; className?: string; label?: string }

export default function CtCanvas({ hu, window, size, className, label }: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  useLayoutEffect(() => draw(ref.current!, hu, window, size), [hu, window, size])
  return <canvas ref={ref} className={className} role={label ? 'img' : undefined} aria-label={label} aria-hidden={!label} />
}
