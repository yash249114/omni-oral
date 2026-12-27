import { AnimatePresence, motion } from 'framer-motion'
import { History as HistoryIcon, Trash2, X } from 'lucide-react'
import { memo } from 'react'
import type { Case } from '../lib/history'
import { ease, spring } from './ui'

const DOT = { refer: 'bg-coral', indeterminate: 'bg-amber', routine: 'bg-teal' } as const

function when(t: number) {
  const d = new Date(t), now = new Date()
  const same = d.toDateString() === now.toDateString()
  return same ? d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : d.toLocaleDateString([], { day: 'numeric', month: 'short' })
}

/** Recent screenings, kept only in this browser (IndexedDB). Click to reopen a case. */
const History = memo(function History({ cases, activeId, onOpen, onDelete, onClear }: {
  cases: Case[]; activeId: string | null; onOpen: (c: Case) => void; onDelete: (id: string) => void; onClear: () => void
}) {
  if (!cases.length) return null
  return (
    <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, ease }} className="glass mt-6 rounded-3xl p-5">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-widest text-mute"><HistoryIcon size={13} /> Case history · {cases.length} on this device</span>
        <button type="button" onClick={onClear} className="flex items-center gap-1 text-[11px] text-mute transition-colors hover:text-coral"><Trash2 size={12} /> clear</button>
      </div>
      <div className="mt-4 flex gap-3 overflow-x-auto pb-2 [scrollbar-width:thin]">
        <AnimatePresence initial={false}>
          {cases.map((c) => {
            const d = c.result.decision ?? (c.result.probability >= 0.5 ? 'refer' : 'routine')
            const active = c.id === activeId
            return (
              <motion.div key={c.id} layout initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.8 }} transition={spring}
                className={`group relative w-36 shrink-0 overflow-hidden rounded-2xl border bg-paper/60 text-left transition-colors ${active ? 'border-teal' : 'border-line hover:border-fg/30'}`}>
                <button type="button" onClick={() => onOpen(c)} className="block w-full text-left" aria-label={`Reopen case ${c.id}`}>
                  <img src={c.thumb} alt="" className="aspect-square w-full object-cover transition-transform duration-500 group-hover:scale-105" />
                  <div className="p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-display text-lg tabular-nums">{(c.result.probability * 100).toFixed(0)}%</span>
                      <span className={`h-2 w-2 rounded-full ${DOT[d]}`} title={d} />
                    </div>
                    <div className="mt-0.5 truncate font-mono text-[9px] text-mute">{when(c.at)} · {d}</div>
                  </div>
                </button>
                <button type="button" onClick={() => onDelete(c.id)} aria-label="Delete case"
                  className="absolute right-1.5 top-1.5 grid h-6 w-6 place-items-center rounded-full bg-paper/90 text-mute opacity-0 transition group-hover:opacity-100 hover:text-coral"><X size={12} /></button>
              </motion.div>
            )
          })}
        </AnimatePresence>
      </div>
    </motion.div>
  )
})

export default History
