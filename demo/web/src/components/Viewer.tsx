import { useState } from 'react'
import type { WindowName } from '../image'
import CtCanvas from './CtCanvas'

type Props = { input: Int16Array; output: Int16Array | null; window: WindowName; title: string }

export default function Viewer({ input, output, window, title }: Props) {
  const [split, setSplit] = useState(50)
  return (
    <figure className="card viewer">
      <figcaption>{title}</figcaption>
      <div className="viewer__frame">
        <CtCanvas hu={input} window={window} label={`${title}, original`} />
        {output && (
          <>
            <div className="viewer__after" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
              <CtCanvas hu={output} window={window} label={`${title}, denoised`} />
            </div>
            <div className="viewer__line" style={{ left: `${split}%` }} />
            <input
              type="range"
              min={0}
              max={100}
              value={split}
              onChange={(e) => setSplit(Number(e.target.value))}
              aria-label="Compare original and denoised"
            />
            <span className="badge viewer__tag viewer__tag--l">Original</span>
            <span className="badge viewer__tag viewer__tag--r">Denoised</span>
          </>
        )}
      </div>
    </figure>
  )
}
