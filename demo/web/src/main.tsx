import '@fontsource/space-grotesk/700.css'
import '@fontsource/work-sans/500.css'
import '@fontsource/work-sans/700.css'
import '@fontsource/space-mono/700.css'
import './styles.css'
import { createRoot } from 'react-dom/client'
import App from './App'
import { wake } from './api'
import { startSquareCursor } from './cursor'

wake()
startSquareCursor()
createRoot(document.getElementById('root')!).render(<App />)
