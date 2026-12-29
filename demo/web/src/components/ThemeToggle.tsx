import { useRef, useState } from 'react'
import moon from '../../media/dark.png'
import sun from '../../media/light.png'
import { currentTheme, switchTheme } from '../theme'

export default function ThemeToggle() {
  const [theme, setTheme] = useState(currentTheme)
  const track = useRef<HTMLSpanElement>(null)
  const toggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    switchTheme(next, track.current!, () => setTheme(next))
  }
  return (
    <label className="toggle">
      <input type="checkbox" role="switch" aria-label="Dark mode" checked={theme === 'dark'} onChange={toggle} />
      <span ref={track} className="toggle__track">
        <span className="toggle__knob">
          <img src={theme === 'dark' ? moon : sun} alt="" />
        </span>
      </span>
    </label>
  )
}
