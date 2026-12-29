import { Client } from '@gradio/client'

export type ScoreName = 'SSIM' | 'GMSD' | 'FSIM' | 'LPIPS'
export type Scores = Record<ScoreName, number>
export type Step = { action: string; state: 'running' | 'done'; seconds?: number }
export type Status = 'waking' | 'ready' | 'offline'
type Event =
  | { type: 'start'; device: string }
  | ({ type: 'step'; index: number } & Step)
  | { type: 'result'; actions: string[]; before: Scores; after: Scores; image: string }
export type Result = { actions: string[]; before: Scores; after: Scores; image: Uint16Array }

const URL_ = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:7860'
const GIVE_UP_MS = 5 * 60_000
const TRY_MS = 15_000

let status: Status = 'waking'
let client: Promise<Client> | null = null
const listeners = new Set<() => void>()

function setStatus(s: Status) {
  status = s
  listeners.forEach((f) => f())
}

export const getStatus = () => status
export function onStatus(f: () => void) {
  listeners.add(f)
  return () => void listeners.delete(f)
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
const timeout = <T,>(p: Promise<T>, ms: number) =>
  Promise.race([p, sleep(ms).then(() => Promise.reject(new Error('timed out')))])

async function connect(): Promise<Client> {
  const until = Date.now() + GIVE_UP_MS
  for (;;) {
    fetch(URL_, { mode: 'no-cors', cache: 'no-store' }).catch(() => {})
    try {
      const c = await timeout(Client.connect(URL_, { events: ['data', 'status'] }), TRY_MS)
      await timeout(c.predict('/health', {}), TRY_MS)
      setStatus('ready')
      return c
    } catch (e) {
      if (Date.now() > until) {
        client = null
        setStatus('offline')
        throw new Error('The model server is not answering. Try again in a few minutes.', { cause: e })
      }
      await sleep(4000)
    }
  }
}

export function wake(): Promise<Client> {
  if (!client) {
    setStatus('waking')
    client = connect()
    client.catch(() => {})
  }
  return client
}

function renewSession() {
  client = connect()
  client.catch(() => {})
}

async function pipe(data: BlobPart, stream: CompressionStream | DecompressionStream) {
  return new Response(new Blob([data]).stream().pipeThrough(stream)).arrayBuffer()
}

export async function encode(slices: Int16Array<ArrayBuffer>): Promise<string> {
  const bytes = new Uint8Array(await pipe(slices, new CompressionStream('gzip')))
  let s = ''
  for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768))
  return btoa(s)
}

export async function decode(data: string): Promise<Uint16Array> {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0))
  return new Uint16Array(await pipe(bytes, new DecompressionStream('gzip')))
}

const isQuotaError = (message: string) => /quota|runs limit|gpu limit|no gpu/i.test(message)
let gpuSpent = false

export async function predict(
  slices: Int16Array<ArrayBuffer>,
  signal: AbortSignal,
  onStep: (index: number, step: Step) => void,
  onCpu: () => void,
): Promise<Result> {
  const [c, body] = await Promise.all([wake(), encode(slices)])
  signal.throwIfAborted()
  if (!gpuSpent) {
    try {
      return await submit(c, '/predict', body, signal, onStep)
    } catch (e) {
      signal.throwIfAborted()
      if (!isQuotaError((e as Error).message)) throw e
      gpuSpent = true
    }
  }
  onCpu()
  return submit(c, '/predict_cpu', body, signal, onStep)
}

async function submit(
  c: Client,
  endpoint: string,
  body: string,
  signal: AbortSignal,
  onStep: (index: number, step: Step) => void,
): Promise<Result> {
  const job = c.submit(endpoint, { slices: body })
  let live = false
  const cancel = () => void (live && job.cancel().catch(() => {}))
  signal.addEventListener('abort', renewSession)
  signal.addEventListener('abort', cancel)
  let result: Result | null = null
  try {
    for await (const msg of job) {
      if (msg.type === 'data' && !live) {
        live = true
        if (signal.aborted) cancel()
      }
      if (live) signal.throwIfAborted()
      if (msg.type === 'status' && msg.stage === 'error') {
        if (msg.broken) {
          client = null
          void wake()
        }
        throw new Error(typeof msg.message === 'string' && msg.message ? msg.message : 'The model server stopped unexpectedly. Try again.')
      }
      if (msg.type !== 'data') continue
      const e = (msg.data as unknown[])[0] as Event
      if (e?.type === 'step') onStep(e.index, { action: e.action, state: e.state, seconds: e.seconds })
      if (e?.type === 'result') result = { ...e, image: await decode(e.image) }
    }
  } finally {
    signal.removeEventListener('abort', renewSession)
    signal.removeEventListener('abort', cancel)
  }
  signal.throwIfAborted()
  if (!result) throw new Error('The model server sent no result. Try again.')
  return result
}
