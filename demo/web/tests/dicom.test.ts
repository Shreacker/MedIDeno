import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { expect, test } from 'vitest'
import { SIZE, groupSeries, loadFiles, modelInput, neighbours, roundHalfEven, sortSlices, type Slice } from '../src/dicom'

const slice = (z: number, series = 'a'): Slice => ({ z, series, name: `${z}`, hu: new Int16Array(SIZE * SIZE).fill(z) })

test('rounds halves to even like numpy', () => {
  expect([0.5, 1.5, 2.5, -0.5, -1.5, 2.4].map((v) => roundHalfEven(v) + 0)).toEqual([0, 2, 2, 0, -2, 2])
})

test('sorts by position and rejects missing positions', () => {
  expect(sortSlices([slice(5), slice(-2), slice(1)]).map((s) => s.z)).toEqual([-2, 1, 5])
  expect(() => sortSlices([slice(NaN), slice(1)])).toThrow()
})

test('splits series, largest first', () => {
  expect(groupSeries([slice(1, 'b'), slice(2), slice(1)]).map((g) => g.slices.length)).toEqual([2, 1])
})

test('repeats edge slices and a single slice', () => {
  expect(neighbours(10, 0)).toEqual([0, 0, 0, 0, 1, 2, 3])
  expect(neighbours(10, 9)).toEqual([6, 7, 8, 9, 9, 9, 9])
  expect(neighbours(1, 0)).toEqual([0, 0, 0, 0, 0, 0, 0])
  const x = modelInput([slice(3)], 0)
  expect(x.length).toBe(7 * SIZE * SIZE)
  expect(x.every((v) => v === 3)).toBe(true)
})

test('reports files that are not DICOM', async () => {
  const r = await loadFiles([new File(['hello'], 'a.txt')], () => {})
  expect(r.series).toEqual([])
  expect(r.skipped[0].reason).toBe('not a readable DICOM file')
})

const ref = process.env.HU_REFERENCE
test.skipIf(!ref || !existsSync(ref))('matches load_series on a real series', { timeout: 60_000 }, async () => {
  const { dir, z, sha1 } = JSON.parse(readFileSync(ref!, 'utf8'))
  const files = readdirSync(dir).map((n) => new File([readFileSync(`${dir}/${n}`)], n))
  const { series, skipped } = await loadFiles(files, () => {})
  expect(skipped).toEqual([])
  expect(series[0].slices.map((s) => s.z)).toEqual(z)
  expect(series[0].slices.map((s) => createHash('sha1').update(new Uint8Array(s.hu.buffer)).digest('hex'))).toEqual(sha1)
})
