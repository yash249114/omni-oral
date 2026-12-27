/** Local case history in IndexedDB: nothing leaves the browser. Keeps the newest MAX cases. */
import type { Meta, Prediction } from './api'

export type Case = { id: string; at: number; meta: Meta; result: Prediction; truth: string | null; thumb: string }
const DB = 'omni-oral', STORE = 'cases', MAX = 40

function open(): Promise<IDBDatabase> {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1)
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: 'id' })
    r.onsuccess = () => res(r.result)
    r.onerror = () => rej(r.error)
  })
}

function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T> | void): Promise<T | undefined> {
  return open().then((db) => new Promise((res, rej) => {
    const t = db.transaction(STORE, mode)
    const req = fn(t.objectStore(STORE))
    t.oncomplete = () => { res(req ? (req.result as T) : undefined); db.close() }
    t.onerror = () => { rej(t.error); db.close() }
  }))
}

export const newCaseId = () => {
  const d = new Date()
  const p = (n: number) => String(n).padStart(2, '0')
  return `OO-${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`
}

/** Small JPEG thumbnail of the analysed (224 px) input, for the history list. */
export async function thumbnail(src: string, size = 96): Promise<string> {
  const img = new Image(); img.src = src
  await img.decode()
  const c = document.createElement('canvas'); c.width = c.height = size
  c.getContext('2d')!.drawImage(img, 0, 0, size, size)
  return c.toDataURL('image/jpeg', 0.8)
}

export async function listCases(): Promise<Case[]> {
  try {
    const all = (await tx<Case[]>('readonly', (s) => s.getAll())) ?? []
    return all.sort((a, b) => b.at - a.at)
  } catch { return [] }
}

export async function saveCase(c: Case) {
  await tx('readwrite', (s) => s.put(c))
  const all = await listCases()
  for (const old of all.slice(MAX)) await tx('readwrite', (s) => s.delete(old.id))
}

export const deleteCase = (id: string) => tx('readwrite', (s) => s.delete(id))
export const clearCases = () => tx('readwrite', (s) => s.clear())
