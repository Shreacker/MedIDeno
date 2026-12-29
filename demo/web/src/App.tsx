import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { getStatus, onStatus, predict, wake, type Scores, type Step } from './api'
import Dropzone from './components/Dropzone'
import History from './components/History'
import { ScoreTable, Steps, TOOLS } from './components/Report'
import Stack from './components/Stack'
import ThemeToggle from './components/ThemeToggle'
import Viewer from './components/Viewer'
import { loadFiles, modelInput, type Series, type Skipped } from './dicom'
import { addRun, clearRuns, deleteRun, listRuns, type Run } from './history'
import { toHu, WINDOWS, type WindowName } from './image'

type Work = {
  key: string
  title: string
  input: Int16Array
  output: Int16Array | null
  steps: Step[]
  scores: { before: Scores; after: Scores } | null
  error: string | null
  cpu?: boolean
}

const STATUS = { waking: 'Model waking up', ready: 'Model ready', offline: 'Model offline' }
const STRIP = Object.entries(TOOLS).filter(([k]) => k !== 'stop').map(([, v]) => v).join('  ///  ') + '  ///  '

export default function App() {
  const status = useSyncExternalStore(onStatus, getStatus)
  const [series, setSeries] = useState<Series[]>([])
  const [active, setActive] = useState(0)
  const [skipped, setSkipped] = useState<Skipped[]>([])
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [work, setWork] = useState<Work | null>(null)
  const [view, setView] = useState<WindowName>('Soft tissue')
  const [runs, setRuns] = useState<Run[]>([])
  const job = useRef<AbortController | null>(null)
  const bench = useRef<HTMLDivElement>(null)

  const refresh = () => listRuns().then(setRuns, () => setNotice('This browser is blocking storage, so history is off.'))
  useEffect(() => void refresh(), [])

  const slices = series[active]?.slices ?? []

  const run = async (list: Series['slices'], index: number) => {
    job.current?.abort()
    const ctl = (job.current = new AbortController())
    const update = (f: (w: Work) => Partial<Work>) =>
      !ctl.signal.aborted && setWork((w) => (w ? { ...w, ...f(w) } : w))
    const input = list[index].hu
    const title = list.length > 1 ? `Slice ${index + 1} of ${list.length}` : 'Single slice'
    setSelected(index)
    setWork({ key: `${Date.now()}`, title, input, output: null, steps: [], scores: null, error: null })
    try {
      const r = await predict(
        modelInput(list, index),
        ctl.signal,
        (i, s) => update((w) => ({ steps: Object.assign([...w.steps], { [i]: s }) })),
        () => update(() => ({ cpu: true })),
      )
      const output = toHu(r.image)
      const scores = { before: r.before, after: r.after }
      update(() => ({ output, scores }))
      try {
        await addRun({ date: Date.now(), slice: index + 1, total: list.length, input, output, actions: r.actions, ...scores })
        await refresh()
      } catch {
        setNotice('The result could not be saved to history. Browser storage may be full.')
      }
    } catch (e) {
      update(() => ({ error: (e as Error).message }))
    }
  }

  const reset = () => {
    job.current?.abort()
    setSelected(null)
    setWork(null)
  }

  const onFiles = async (files: File[]) => {
    reset()
    setNotice(null)
    setSeries([])
    setSkipped([])
    setProgress({ done: 0, total: files.length })
    try {
      const loaded = await loadFiles(files, (done) => setProgress({ done, total: files.length }))
      setSeries(loaded.series)
      setSkipped(loaded.skipped)
      setActive(0)
      if (!loaded.series.length) setNotice('No usable CT slices were found.')
      else if (loaded.series.length === 1 && loaded.series[0].slices.length === 1) void run(loaded.series[0].slices, 0)
    } catch (e) {
      setNotice((e as Error).message)
    } finally {
      setProgress(null)
    }
  }

  const open = (r: Run) => {
    reset()
    setWork({
      key: `run-${r.id}`,
      title: r.total > 1 ? `Slice ${r.slice} of ${r.total}, from history` : 'Single slice, from history',
      input: r.input,
      output: r.output,
      steps: r.actions.map((action) => ({ action, state: 'done' })),
      scores: { before: r.before, after: r.after },
      error: null,
    })
    requestAnimationFrame(() => bench.current?.scrollIntoView({ block: 'start' }))
  }

  const reasons = [...new Set(skipped.map((s) => s.reason))]
  const busy = work && !work.output && !work.error

  return (
    <>
      <nav className="nav">
        <a className="nav__logo" href="#top">MedIDeno</a>
        <button className={`badge status status--${status}`} disabled={status !== 'offline'} onClick={() => void wake()}>
          {STATUS[status]}{status === 'offline' && ', retry'}
        </button>
        <ThemeToggle />
      </nav>

      <main id="top">
        <header className="container hero">
          <div className="hero__text">
            <h1>Clean up low‑dose chest CT</h1>
            <p>A PPO policy looks at your slice, picks up to 5 denoising tools in order, and stops when it is done.</p>
            <span className="badge sticker">13 actions</span>
            <span className="badge badge--info sticker--alt">4 quality scores</span>
          </div>
          <Dropzone progress={progress} onFiles={onFiles} />
        </header>

        <div className="container messages" role="status">
          {notice && <p className="card message">{notice}</p>}
          {skipped.length > 0 && (
            <p className="card message">Skipped {skipped.length} {skipped.length === 1 ? 'file' : 'files'}: {reasons.join('; ')}.</p>
          )}
        </div>

        {slices.length > 1 && (
          <section className="container" aria-label="Slice stack">
            <div className="row row--between">
              <h2>Pick a slice</h2>
              {series.length > 1 && (
                <label className="row">
                  Series
                  <select className="input" value={active} onChange={(e) => { reset(); setActive(Number(e.target.value)) }}>
                    {series.map((s, i) => <option key={s.id} value={i}>{i + 1}: {s.slices.length} slices</option>)}
                  </select>
                </label>
              )}
            </div>
            <Stack key={series[active].id} slices={slices} selected={selected} window={view} onSelect={(i) => i !== selected && void run(slices, i)} />
          </section>
        )}

        {work && (
          <section className="container bench" ref={bench} aria-label="Prediction">
            <div key={work.key} className="bench__image">
              <Viewer input={work.input} output={work.output} window={view} title={work.title} />
              <div className="row" role="group" aria-label="Display window">
                {(Object.keys(WINDOWS) as WindowName[]).map((w) => (
                  <button key={w} className={`btn btn--small ${w === view ? '' : 'btn--plain'}`} aria-pressed={w === view} onClick={() => setView(w)}>{w}</button>
                ))}
              </div>
            </div>
            <div className="card bench__report">
              <h3>Tools used</h3>
              {busy && work.steps.length === 0 && (
                <p>{status === 'waking' ? 'Queued. Prediction starts when the model is awake.' : 'Sending the slice to the model.'}</p>
              )}
              <Steps steps={work.steps} />
              {work.error && (
                <div role="alert">
                  <p>{work.error}</p>
                  {selected !== null && <button className="btn" onClick={() => void run(slices, selected)}>Try again</button>}
                </div>
              )}
              {work.scores && (
                <>
                  <h3>Scores</h3>
                  <ScoreTable {...work.scores} />
                </>
              )}
              {work.cpu && <p className="note">Running on the CPU because today's free GPU runs are used up. Expect about 10 seconds per slice.</p>}
              {slices.length === 1 && selected !== null && (
                <p className="note">One slice was repeated 7 times. The model was trained on 7 neighbouring slices, so a full stack is preferred.</p>
              )}
            </div>
          </section>
        )}

        <div className="marquee" aria-hidden="true"><span>{STRIP}{STRIP}</span></div>

        <History runs={runs} window={view} onOpen={open} onDelete={(id) => void deleteRun(id).then(refresh)} onClear={() => void clearRuns().then(refresh)} />
      </main>
      <footer className="footer">Research demo. Not for diagnosis or treatment decisions.</footer>
    </>
  )
}
