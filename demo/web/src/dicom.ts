import dicomParser from 'dicom-parser'

export const SIZE = 512
export const N_SLICES = 7
const HU_MIN = -1024
const HU_MAX = 3071
const CT = '1.2.840.10008.5.1.4.1.1.2'
const UNCOMPRESSED = ['1.2.840.10008.1.2', '1.2.840.10008.1.2.1']

export type Slice = { z: number; hu: Int16Array; name: string; series: string }
export type Series = { id: string; slices: Slice[] }
export type Skipped = { name: string; reason: string }
export type Loaded = { series: Series[]; skipped: Skipped[] }

export function roundHalfEven(v: number): number {
  const f = Math.floor(v)
  const d = v - f
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1
}

export function parseSlice(buffer: ArrayBuffer, name: string): Slice {
  let ds: dicomParser.DataSet
  try {
    ds = dicomParser.parseDicom(new Uint8Array(buffer))
  } catch {
    throw new Error('not a readable DICOM file')
  }
  if (ds.string('x00080016') !== CT) throw new Error('not a CT image')
  if (!UNCOMPRESSED.includes(ds.string('x00020010') ?? '')) throw new Error('compressed DICOM is not supported')
  if (ds.uint16('x00280010') !== SIZE || ds.uint16('x00280011') !== SIZE) throw new Error(`not ${SIZE} x ${SIZE} pixels`)
  if (ds.uint16('x00280100') !== 16) throw new Error('not 16-bit')
  const px = ds.elements.x7fe00010
  if (!px || px.length < SIZE * SIZE * 2) throw new Error('no pixel data')

  const z = Number(ds.string('x00200032')?.split('\\')[2] ?? ds.string('x00201041') ?? NaN)
  const slope = Math.fround(ds.floatString('x00281053') ?? 1)
  const intercept = Math.fround(ds.floatString('x00281052') ?? 0)
  const signed = ds.uint16('x00280103') === 1
  const view = new DataView(ds.byteArray.buffer, ds.byteArray.byteOffset + px.dataOffset, SIZE * SIZE * 2)
  const hu = new Int16Array(SIZE * SIZE)
  for (let i = 0; i < hu.length; i++) {
    const raw = signed ? view.getInt16(i * 2, true) : view.getUint16(i * 2, true)
    const v = roundHalfEven(Math.fround(Math.fround(raw * slope) + intercept))
    hu[i] = Math.min(HU_MAX, Math.max(HU_MIN, v))
  }
  return { z, hu, name, series: ds.string('x0020000e') ?? '' }
}

export function groupSeries(slices: Slice[]): Series[] {
  const groups = new Map<string, Slice[]>()
  for (const s of slices) groups.set(s.series, [...(groups.get(s.series) ?? []), s])
  return [...groups]
    .map(([id, list]) => ({ id, slices: sortSlices(list) }))
    .sort((a, b) => b.slices.length - a.slices.length)
}

export function sortSlices(slices: Slice[]): Slice[] {
  if (slices.length > 1 && slices.some((s) => !Number.isFinite(s.z)))
    throw new Error('Some slices have no position, so the stack cannot be sorted.')
  return [...slices].sort((a, b) => a.z - b.z)
}

export function neighbours(total: number, index: number, n = N_SLICES): number[] {
  const k = n >> 1
  return Array.from({ length: n }, (_, i) => Math.min(total - 1, Math.max(0, index - k + i)))
}

export function modelInput(slices: Slice[], index: number): Int16Array<ArrayBuffer> {
  const out = new Int16Array(N_SLICES * SIZE * SIZE)
  neighbours(slices.length, index).forEach((j, i) => out.set(slices[j].hu, i * SIZE * SIZE))
  return out
}

export async function loadFiles(files: File[], onProgress: (done: number) => void): Promise<Loaded> {
  const slices: Slice[] = []
  const skipped: Skipped[] = []
  let next = 0
  let done = 0
  const worker = async () => {
    while (next < files.length) {
      const file = files[next++]
      try {
        slices.push(parseSlice(await file.arrayBuffer(), file.name))
      } catch (e) {
        skipped.push({ name: file.name, reason: (e as Error).message })
      }
      onProgress(++done)
    }
  }
  await Promise.all(Array.from({ length: 6 }, worker))
  return { series: groupSeries(slices), skipped }
}
