import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import type { Slice } from '../dicom'
import type { WindowName } from '../image'
import CtCanvas from './CtCanvas'

const STEP = 15
const CARD = 96
const POP = 200
const PUSH = (POP - STEP) / 2
const PAD = PUSH + 16

type Props = { slices: Slice[]; selected: number | null; window: WindowName; onSelect: (i: number) => void }

export default function Stack({ slices, selected, window, onSelect }: Props) {
  const view = useRef<HTMLDivElement>(null)
  const last = useRef(selected ?? slices.length >> 1)
  const [hover, setHover] = useState<number | null>(null)
  const [seen, setSeen] = useState({ from: 0, to: 60, left: 0, width: 0 })
  const total = slices.length
  const width = total * STEP + 2 * PAD

  const measure = () => {
    const { scrollLeft, clientWidth } = view.current!
    setSeen({
      from: Math.floor((scrollLeft - PAD - POP) / STEP),
      to: Math.ceil((scrollLeft + clientWidth + POP) / STEP),
      left: scrollLeft,
      width: clientWidth,
    })
  }
  useEffect(() => {
    const el = view.current!
    el.scrollLeft = (el.scrollWidth - el.clientWidth) / 2
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [slices])

  const indexAt = (e: { clientX: number }) => {
    const el = view.current!
    const x = e.clientX - el.getBoundingClientRect().left - el.clientLeft + el.scrollLeft - PAD
    return Math.min(total - 1, Math.max(0, Math.floor(x / STEP)))
  }
  const onScrollbar = (e: { clientY: number }) => {
    const el = view.current!
    return e.clientY >= el.getBoundingClientRect().top + el.clientTop + el.clientHeight
  }
  const point = (e: PointerEvent) => (onScrollbar(e) ? setHover(null) : focus(indexAt(e)))
  const focus = (i: number) => {
    last.current = i
    setHover(i)
  }
  const onKeyDown = (e: KeyboardEvent) => {
    const at = hover ?? last.current
    const to = { ArrowLeft: at - 1, ArrowRight: at + 1, PageUp: at - 10, PageDown: at + 10, Home: 0, End: total - 1 }[e.key]
    if (to !== undefined) {
      e.preventDefault()
      const i = Math.min(total - 1, Math.max(0, to))
      focus(i)
      const el = view.current!
      el.scrollLeft = PAD + i * STEP - el.clientWidth / 2
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      onSelect(at)
    }
  }

  const cards = []
  for (let i = Math.max(0, seen.from); i <= Math.min(total - 1, seen.to); i++) {
    const popped = i === hover
    const shift = hover === null || popped ? 0 : i < hover ? -PUSH : PUSH
    const x = PAD + i * STEP + shift - (popped ? PUSH : 0)
    const resting = hover !== null && i < hover ? Math.min(CARD, (hover - i) * STEP + 3) : CARD
    const style = { transform: `translateX(${x}px)`, width: popped ? POP : resting, zIndex: i }
    if (i === selected) {
      cards.push(<div key={`slot-${i}`} className="slot" style={{ ...style, width: popped ? POP : STEP }} aria-hidden />)
      continue
    }
    cards.push(
      <div
        key={i}
        id={`slice-${i}`}
        role="option"
        aria-selected={false}
        aria-label={`Slice ${i + 1} of ${total}`}
        className={`slice${popped ? ' slice--away' : ''}`}
        style={style}
      />,
    )
  }

  const pulled = hover !== null && hover !== selected ? hover : null
  const pulledLeft = pulled === null ? 0 : Math.min(seen.width - POP, Math.max(0, PAD + pulled * STEP - PUSH - seen.left))

  return (
    <div className="stack-area">
      <div
        ref={view}
        className="stack"
        role="listbox"
        tabIndex={0}
        aria-label="CT slices. Use the arrow keys to browse and Enter to choose."
        aria-activedescendant={hover !== null && hover !== selected ? `slice-${hover}` : undefined}
        onScroll={measure}
        onPointerMove={point}
        onPointerDown={point}
        onPointerLeave={(e: PointerEvent) => e.pointerType === 'mouse' && setHover(null)}
        onFocus={(e) => e.target.matches(':focus-visible') && setHover(last.current)}
        onBlur={() => setHover(null)}
        onKeyDown={onKeyDown}
        onClick={(e) => !onScrollbar(e) && onSelect(indexAt(e))}
      >
        <div className="stack__track" style={{ width }}>{cards}</div>
      </div>
      {pulled !== null && (
        <div key={pulled} className="slice slice--pop" style={{ left: pulledLeft, width: POP, height: POP }} aria-hidden>
          <CtCanvas hu={slices[pulled].hu} window={window} size={128} />
          <span className="slice__n">{pulled + 1} / {total}</span>
        </div>
      )}
    </div>
  )
}
