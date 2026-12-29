import { useState } from 'react'
import type { Run } from '../history'
import type { WindowName } from '../image'
import CtCanvas from './CtCanvas'

type Props = {
  runs: Run[]
  window: WindowName
  onOpen: (r: Run) => void
  onDelete: (id: number) => void
  onClear: () => void
}

const mean = (s: Run['after']) => Object.values(s).reduce((a, b) => a + b, 0) / 4

export default function History({ runs, window, onOpen, onDelete, onClear }: Props) {
  const [sure, setSure] = useState(false)
  return (
    <section className="container section" id="history">
      <div className="row row--between">
        <h2>History</h2>
        {runs.length > 0 &&
          (sure ? (
            <div className="row">
              <button className="btn btn--secondary" onClick={() => { onClear(); setSure(false) }}>Delete all {runs.length}</button>
              <button className="btn btn--plain" onClick={() => setSure(false)}>Keep</button>
            </div>
          ) : (
            <button className="btn btn--plain" onClick={() => setSure(true)}>Clear all</button>
          ))}
      </div>
      <p>{runs.length ? 'Saved in this browser only.' : 'Predictions you run are saved here, in this browser only.'}</p>
      <ul className="history">
        {runs.map((r) => (
          <li key={r.id} className="card history__item">
            <CtCanvas hu={r.output} window={window} size={256} />
            <strong>{r.total > 1 ? `Slice ${r.slice} of ${r.total}` : 'Single slice'}</strong>
            <span className="mono">{new Date(r.date).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</span>
            <span className="mono">Mean score {mean(r.before).toFixed(3)} → {mean(r.after).toFixed(3)}</span>
            <div className="row">
              <button className="btn btn--small" onClick={() => onOpen(r)}>Open</button>
              <button className="btn btn--small btn--plain" onClick={() => onDelete(r.id!)}>Delete</button>
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}
