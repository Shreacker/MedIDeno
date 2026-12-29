import { openDB, type DBSchema } from 'idb'
import type { Scores } from './api'

export type Run = {
  id?: number
  date: number
  slice: number
  total: number
  input: Int16Array
  output: Int16Array
  actions: string[]
  before: Scores
  after: Scores
}

interface Schema extends DBSchema {
  runs: { key: number; value: Run }
}

const db = () =>
  openDB<Schema>('medideno', 1, {
    upgrade: (d) => void d.createObjectStore('runs', { keyPath: 'id', autoIncrement: true }),
  })

export const listRuns = async () => (await (await db()).getAll('runs')).reverse()
export const addRun = async (run: Run) => (await db()).add('runs', run)
export const deleteRun = async (id: number) => (await db()).delete('runs', id)
export const clearRuns = async () => (await db()).clear('runs')
