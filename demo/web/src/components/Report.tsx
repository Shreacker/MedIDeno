import type { ScoreName, Scores, Step } from '../api'

const LABELS: Record<ScoreName, string> = { SSIM: 'SSIM', GMSD: 'exp(-GMSD)', FSIM: 'FSIM', LPIPS: '1-LPIPS' }
export const TOOLS: Record<string, string> = {
  stop: 'Stop',
  den: 'ResUNet denoiser',
  den_half: 'ResUNet denoiser, half strength',
  usgf_strong: 'Guided filter, strong',
  usgf_mild: 'Guided filter, mild',
  jbf_light: 'Joint bilateral filter, light',
  jbf_strong: 'Joint bilateral filter, strong',
  nlm: 'Non-local means',
  tv: 'Total variation',
  wavelet: 'Wavelet shrinkage',
  zblend_light: 'Neighbour blend, light',
  zblend_strong: 'Neighbour blend, strong',
  sharpen: 'Sharpen',
}

export function Steps({ steps }: { steps: Step[] }) {
  return (
    <ol className="steps" aria-live="polite">
      {steps.map((s, i) => (
        <li key={i} className={`step step--${s.state}`}>
          <span>{TOOLS[s.action] ?? s.action}</span>
          <span className="mono">{s.state === 'running' ? 'running' : s.action === 'stop' ? 'done' : s.seconds !== undefined ? `${s.seconds.toFixed(2)} s` : ''}</span>
        </li>
      ))}
    </ol>
  )
}

export function ScoreTable({ before, after }: { before: Scores; after: Scores }) {
  return (
    <>
      <table className="scores">
        <thead>
          <tr><th>Score</th><th>Before</th><th>After</th><th>Change</th></tr>
        </thead>
        <tbody>
          {(Object.keys(LABELS) as ScoreName[]).map((k) => {
            const d = after[k] - before[k]
            return (
              <tr key={k}>
                <th scope="row">{LABELS[k]}</th>
                <td>{before[k].toFixed(3)}</td>
                <td className="scores__after">{after[k].toFixed(3)}</td>
                <td>{d >= 0 ? '+' : '−'}{Math.abs(d).toFixed(3)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="note">Predicted by the grader network without a full-dose reference. Higher is better for all four.</p>
    </>
  )
}
