import { useEffect, useRef, useState, type DragEvent } from 'react'

type Props = { progress: { done: number; total: number } | null; onFiles: (f: File[]) => void }

async function walk(entry: FileSystemEntry): Promise<File[]> {
  if (entry.isFile) return [await new Promise<File>((ok, no) => (entry as FileSystemFileEntry).file(ok, no))]
  const reader = (entry as FileSystemDirectoryEntry).createReader()
  const out: File[] = []
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no))
    if (!batch.length) return out
    for (const e of batch) out.push(...(await walk(e)))
  }
}

export default function Dropzone({ progress, onFiles }: Props) {
  const files = useRef<HTMLInputElement>(null)
  const folder = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  useEffect(() => folder.current!.setAttribute('webkitdirectory', ''), [])

  const onDrop = async (e: DragEvent) => {
    e.preventDefault()
    setOver(false)
    const entries = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry()).filter((x) => x !== null)
    const found = (await Promise.all(entries.map(walk))).flat()
    if (found.length) onFiles(found)
  }
  const pick = (input: HTMLInputElement) => {
    const list = [...(input.files ?? [])]
    input.value = ''
    if (list.length) onFiles(list)
  }

  return (
    <div
      className={`card drop${over ? ' drop--over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true) }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
    >
      <p className="drop__title">{progress ? `Reading ${progress.done} of ${progress.total}` : 'Drop a DICOM file or a folder of CT slices'}</p>
      <div className="row">
        <button className="btn" disabled={!!progress} onClick={() => files.current!.click()}>Choose files</button>
        <button className="btn btn--secondary" disabled={!!progress} onClick={() => folder.current!.click()}>Choose folder</button>
      </div>
      <p className="note">Files are read in your browser. Only the pixels of the 7 slices around your choice are sent to the model, never patient details.</p>
      <input ref={files} type="file" multiple hidden data-testid="files" onChange={(e) => pick(e.target)} />
      <input ref={folder} type="file" multiple hidden onChange={(e) => pick(e.target)} />
    </div>
  )
}
