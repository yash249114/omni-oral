import { animate, AnimatePresence, motion, useMotionValue, useReducedMotion, useTransform } from 'framer-motion'
import { AlertTriangle, CheckCircle2, FileDown, HelpCircle, Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { downloadReport, type Meta, type Prediction } from '../lib/api'
import { ease, spring } from './ui'

type ViewKey = 'input' | 'segmentation' | 'roi' | 'gradcam' | 'occlusion' | 'attention' | 'lesion'
const VIEWS: { k: ViewKey; label: string; note: string }[] = [
  { k: 'input', label: 'Input', note: 'Raw smartphone photograph, resized to 224×224.' },
  { k: 'segmentation', label: 'Cavity', note: 'Block 1 · U-Net oral-cavity segmentation removes gloves, tools and facial background.' },
  { k: 'roi', label: 'ROI', note: 'Cropped region of interest fed to the image encoder (margin keeps peri-lesional tissue).' },
  { k: 'gradcam', label: 'Grad-CAM', note: 'Where the encoders looked when pushing the decision (averaged over every encoder). Brighter = stronger evidence.' },
  { k: 'occlusion', label: 'Occlusion', note: 'Blur one patch at a time and watch the whole ensemble move: the regions whose removal weakens the verdict most. Model-agnostic and faithful.' },
  { k: 'attention', label: 'Attention', note: 'Gated-attention pooling weights over the 7×7 feature map, learnt from image labels only.' },
  { k: 'lesion', label: 'Lesion focus', note: 'Weakly-supervised localisation: box around the strongest evidence. Not a trained lesion detector.' },
]

const R = 92, ARC = 2 * Math.PI * R * 0.75
const toLen = (p: number) => `${ARC * Math.min(Math.max(p, 0), 1)} 999`

/** Gauge driven by one motion value: the arc and the number update without React re-renders. */
function Gauge({ p, range, thr }: { p: number; range?: [number, number]; thr?: number }) {
  const reduce = useReducedMotion()
  const mv = useMotionValue(0)
  const dash = useTransform(mv, toLen)
  const num = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    const set = (v: number) => { if (num.current) num.current.textContent = (v * 100).toFixed(1) }
    if (reduce) { mv.set(p); set(p); return }
    const c = animate(mv, p, { duration: 1.4, ease, onUpdate: set })
    return () => c.stop()
  }, [p, mv, reduce])
  const color = p >= 0.5 ? '#e8553f' : '#0f9b8e'
  const angle = (v: number) => v * 1.5 * Math.PI
  return (
    <div className="relative mx-auto h-60 w-60">
      <svg viewBox="0 0 220 220" className="h-full w-full -rotate-[225deg]">
        <circle cx="110" cy="110" r={R} fill="none" stroke="rgba(15,23,32,.07)" strokeWidth="12" strokeDasharray={`${ARC} 999`} strokeLinecap="round" />
        {range && (
          <motion.circle cx="110" cy="110" r={R} fill="none" stroke={color} strokeOpacity={0.18} strokeWidth="22"
            strokeDasharray={`${ARC * (range[1] - range[0])} 999`} strokeDashoffset={-ARC * range[0]}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.1, duration: 0.6 }} />
        )}
        <motion.circle cx="110" cy="110" r={R} fill="none" stroke={color} strokeWidth="12" strokeLinecap="round" style={{ strokeDasharray: dash }} />
        {Array.from({ length: 31 }).map((_, i) => {
          const a = (i / 30) * 1.5 * Math.PI
          return <line key={i} x1={110 + Math.cos(a) * 72} y1={110 + Math.sin(a) * 72} x2={110 + Math.cos(a) * (i % 5 ? 76 : 80)} y2={110 + Math.sin(a) * (i % 5 ? 76 : 80)} stroke="rgba(15,23,32,.25)" strokeWidth="1" />
        })}
        {thr !== undefined && (
          <line x1={110 + Math.cos(angle(thr)) * 82} y1={110 + Math.sin(angle(thr)) * 82} x2={110 + Math.cos(angle(thr)) * 104} y2={110 + Math.sin(angle(thr)) * 104}
            stroke="#0f1720" strokeWidth="2" strokeLinecap="round" />
        )}
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div>
          <div className="font-display text-6xl tabular-nums"><span ref={num}>0.0</span><span className="text-2xl text-fg/50">%</span></div>
          <div className="mt-1 font-mono text-[10px] uppercase tracking-[0.2em] text-mute">P(OPMD) · calibrated</div>
        </div>
      </div>
    </div>
  )
}

function Bar({ label, p, color, delay }: { label: string; p: number; color: string; delay: number }) {
  return (
    <div>
      <div className="mb-1.5 flex justify-between text-xs"><span className="text-fg/70">{label}</span><span className="font-mono">{(p * 100).toFixed(1)}%</span></div>
      <div className="h-2 overflow-hidden rounded-full bg-fg/5">
        {/* scaleX instead of width: no layout per frame */}
        <motion.div className="h-full origin-left rounded-full" style={{ background: color }} initial={{ scaleX: 0 }} animate={{ scaleX: p }} transition={{ duration: 1.1, delay, ease }} />
      </div>
    </div>
  )
}

const DECISION = {
  refer: { icon: AlertTriangle, t: 'Refer', c: 'text-coral', bg: 'bg-coral/10 border-coral/30' },
  routine: { icon: CheckCircle2, t: 'Routine review', c: 'text-teal', bg: 'bg-teal/10 border-teal/30' },
  indeterminate: { icon: HelpCircle, t: 'Indeterminate · refer', c: 'text-amber', bg: 'bg-amber/10 border-amber/30' },
}

function MemberStrip({ ps, thr }: { ps: number[]; thr: number }) {
  return (
    <div className="relative mt-2 h-7 rounded-full bg-fg/[0.04]">
      <div className="absolute inset-y-1 w-px bg-fg/40" style={{ left: `${thr * 100}%` }} title={`screening threshold ${thr.toFixed(2)}`} />
      {ps.map((p, i) => (
        <motion.span key={i} className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-paper ${p >= 0.5 ? 'bg-coral' : 'bg-teal'}`}
          initial={{ left: '50%', opacity: 0 }} animate={{ left: `${p * 100}%`, opacity: 1 }} transition={{ ...spring, delay: 0.4 + i * 0.05 }} />
      ))}
    </div>
  )
}

function PdfButton({ r, meta, caseId }: { r: Prediction; meta: Meta; caseId: string }) {
  const [state, setState] = useState<'idle' | 'busy' | 'err'>('idle')
  return (
    <button type="button" disabled={state === 'busy'} onClick={async () => {
      setState('busy')
      try { await downloadReport(r, meta, caseId); setState('idle') } catch { setState('err') }
    }} className="group inline-flex items-center gap-2 rounded-full border border-line bg-paper/70 px-4 py-2 text-xs font-medium text-fg/80 backdrop-blur transition hover:border-teal hover:text-teal disabled:opacity-50">
      {state === 'busy' ? <Loader2 size={14} className="animate-spin" /> : <FileDown size={14} className="transition-transform group-hover:translate-y-0.5" />}
      {state === 'err' ? 'PDF failed · retry' : 'Download PDF report'}
    </button>
  )
}

export default function Results({ r, truth, meta, caseId }: { r: Prediction; truth: string | null; meta: Meta; caseId: string }) {
  // whole-frame 'segmentation' (model trained without cavity masks): the Cavity view says nothing
  const views = VIEWS.filter((v) => r.images[v.k] && !(v.k === 'segmentation' && r.cavity_coverage > 0.985))
  const [view, setView] = useState<ViewKey>(r.images.occlusion ? 'occlusion' : 'segmentation')
  const opmd = r.label === 'OPMD'
  const maxC = Math.max(...r.metadata_contributions.map((c) => Math.abs(c.contribution)), 0.01)
  const cur = views.find((v) => v.k === view) ?? views.find((v) => v.k === 'gradcam') ?? views[0]
  const q = r.quality
  const note = view === 'input' && q?.fixes.length ? `Upload after automatic quality correction: ${q.fixes.join(', ')}.` : cur.note
  const dec = DECISION[r.decision ?? (opmd ? 'refer' : 'routine')]
  const members = r.member_probabilities ?? []
  useEffect(() => {
    const w = window as Window & { requestIdleCallback?: (cb: () => void) => number }
    const pre = () => Object.values(r.images).forEach((src) => { if (src) { const im = new Image(); im.src = src; im.decode?.().catch(() => {}) } })
    const id = w.requestIdleCallback ? w.requestIdleCallback(pre) : window.setTimeout(pre, 600)
    return () => { (window as Window & { cancelIdleCallback?: (n: number) => void }).cancelIdleCallback?.(id) }
  }, [r])
  return (
    <motion.div initial={{ opacity: 0, y: 32 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 12 }} transition={{ duration: 0.7, ease }} className="mt-6 grid gap-6 lg:grid-cols-[1fr_1.25fr]">
      {/* verdict */}
      <div className="glass glow-border relative overflow-hidden rounded-3xl p-7">
        <div className="pointer-events-none absolute -right-20 -top-20 h-64 w-64 rounded-full opacity-70" style={{ background: `radial-gradient(circle, ${opmd ? 'rgba(232,85,63,.28)' : 'rgba(15,155,142,.24)'}, transparent 70%)` }} />
        <div className="flex items-center justify-between">
          <span className="font-mono text-[11px] uppercase tracking-widest text-mute">Fused prediction · {caseId}</span>
          {truth && <span className={`font-mono text-[11px] ${truth === r.label ? 'text-teal' : 'text-amber'}`}>{truth === r.label ? '✓ matches ground truth' : `✗ ground truth: ${truth}`}</span>}
        </div>
        <Gauge p={r.probability} range={r.ensemble_range} thr={r.thresholds?.screen} />
        <div className="text-center">
          <div className={`font-display text-4xl ${opmd ? 'text-coral' : 'text-teal'}`}>{opmd ? 'Potentially malignant' : 'Likely benign'}</div>
          <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
            <motion.span initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ ...spring, delay: 0.6 }}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${dec.bg} ${dec.c}`}><dec.icon size={13} />{dec.t}</motion.span>
            <span className="rounded-full border border-line px-3 py-1 text-xs text-mute">{r.risk_band} risk band</span>
            {r.conformal_set && (
              <motion.span initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ ...spring, delay: 0.75 }}
                title="Class-conditional conformal prediction set: contains the true class at least 90% of the time, for OPMD and benign cases separately (calibrated on held-out validation patients)."
                className={`rounded-full border px-3 py-1 font-mono text-[11px] ${r.conformal_set.length === 1 ? 'border-violet/30 bg-violet/10 text-violet' : 'border-amber/30 bg-amber/10 text-amber'}`}>
                90% set {'{'}{r.conformal_set.join(', ') || '∅'}{'}'}
              </motion.span>
            )}
          </div>
          {q?.status === 'poor' && <p className="mx-auto mt-4 max-w-sm text-xs font-medium text-amber">⚠ {q.message}</p>}
          <p className="mx-auto mt-4 max-w-sm text-sm text-fg/70">{r.recommendation}</p>
          <div className="mt-5 flex justify-center"><PdfButton r={r} meta={meta} caseId={caseId} /></div>
        </div>

        {members.length > 1 && (
          <div className="mt-6 border-t border-line pt-5">
            <div className="flex items-baseline justify-between">
              <span className="font-mono text-[11px] uppercase tracking-widest text-mute">Ensemble agreement · {members.length} heads{r.tta && r.tta.length > 1 ? ' · flip TTA' : ''}</span>
              <span className="font-mono text-[11px] text-fg/70">spread ±{((r.uncertainty ?? 0) * 100).toFixed(1)} pts</span>
            </div>
            <MemberStrip ps={members} thr={r.thresholds?.screen ?? 0.5} />
            <div className="mt-1.5 flex justify-between font-mono text-[10px] text-mute"><span>0%</span><span>| screening threshold {((r.thresholds?.screen ?? 0.5) * 100).toFixed(0)}%</span><span>100%</span></div>
          </div>
        )}

        <div className="mt-6 space-y-4 border-t border-line pt-5">
          <div className="font-mono text-[11px] uppercase tracking-widest text-mute">How each modality voted</div>
          {(r.encoders ?? []).length > 1 && r.encoders!.map((e, i) => <Bar key={e.name} label={`Encoder · ${e.name}`} p={e.probability} color="#5d6878" delay={0.15 + i * 0.05} />)}
          <Bar label="Image evidence (neutral metadata)" p={r.image_only_probability} color="#7c5cf0" delay={0.2} />
          <Bar label="Metadata evidence (XGBoost)" p={r.metadata_probability} color="#d4900a" delay={0.3} />
          {r.attention_probability != null && <Bar label="Attention-pooling head (second opinion)" p={r.attention_probability} color="#5d6878" delay={0.4} />}
          <Bar label="Early-fusion ensemble (final, calibrated)" p={r.probability} color={opmd ? '#e8553f' : '#0f9b8e'} delay={0.5} />
        </div>
      </div>

      <div className="grid gap-6">
        {/* visual explanation */}
        <div className="glass rounded-3xl p-5">
          <div className="flex flex-wrap gap-1 rounded-xl border border-line bg-fg/[0.04] p-1" role="tablist">
            {views.map((v) => (
              <button key={v.k} role="tab" aria-selected={view === v.k} onClick={() => setView(v.k)} className={`relative flex-1 rounded-lg px-2.5 py-2 text-sm transition-colors duration-300 ${view === v.k ? 'text-paper' : 'text-fg/60 hover:text-fg'}`}>
                {view === v.k && <motion.span layoutId="view-pill" className="absolute inset-0 -z-0 rounded-lg bg-fg" transition={spring} />}
                <span className="relative whitespace-nowrap">{v.label}</span>
              </button>
            ))}
          </div>
          <div className="relative mt-4 aspect-square overflow-hidden rounded-2xl bg-fg/[0.05] md:aspect-[16/11]">
            {/* only the visible view is in the DOM (cross-fade on switch); the rest are decoded in idle
                time, so mounting the panel no longer decodes seven PNGs in one frame */}
            <AnimatePresence initial={false}>
              <motion.img key={cur.k} src={r.images[cur.k]} alt={cur.label} decoding="async" className="absolute inset-0 h-full w-full object-contain"
                initial={{ opacity: 0, scale: 1.02 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.4, ease }} />
            </AnimatePresence>
            <motion.div key={cur.k} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35, ease }}
              className="absolute bottom-3 left-3 right-3 rounded-xl bg-paper/90 px-4 py-2.5 text-xs text-fg/80">{note}</motion.div>
            {q && <div title={q.issues.length ? q.issues.join(', ') : 'no quality issues'} className={`absolute left-3 top-3 rounded-full bg-paper/90 px-3 py-1 font-mono text-[10px] ${q.status === 'poor' ? 'text-amber' : 'text-teal'}`}>
              quality {q.score}{q.fixes.length ? ` → ${q.score_after}` : ''}/100 · {q.status === 'enhanced' ? 'auto-enhanced' : q.status}</div>}
            <div className="absolute right-3 top-3 rounded-full bg-paper/90 px-3 py-1 font-mono text-[10px] text-teal">cavity {(r.cavity_coverage * 100).toFixed(0)}% of frame</div>
          </div>
        </div>

        {/* metadata SHAP */}
        <div className="glass rounded-3xl p-6">
          <div className="flex items-baseline justify-between">
            <div className="font-mono text-[11px] uppercase tracking-widest text-mute">Risk-factor attribution · SHAP</div>
            <div className="flex gap-3 text-[11px] text-mute"><span><i className="mr-1 inline-block h-2 w-2 rounded-full bg-coral" />raises risk</span><span><i className="mr-1 inline-block h-2 w-2 rounded-full bg-teal" />lowers risk</span></div>
          </div>
          <div className="mt-5 space-y-2.5">
            {r.metadata_contributions.filter((c) => Math.abs(c.contribution) > 1e-4).sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 7).map((c, i) => {
              const w = (Math.abs(c.contribution) / maxC) * 0.5
              const pos = c.contribution > 0
              return (
                <div key={c.feature} className="grid grid-cols-[150px_1fr_56px] items-center gap-3 text-xs">
                  <span className="truncate text-fg/70" title={c.feature}>{c.feature}</span>
                  <div className="relative h-5">
                    <div className="absolute left-1/2 top-0 h-full w-px bg-fg/15" />
                    <motion.div className={`absolute top-1 h-3 w-full rounded-sm ${pos ? 'origin-left bg-coral' : 'origin-right bg-teal'}`} style={pos ? { left: '50%' } : { right: '50%' }}
                      initial={{ scaleX: 0 }} animate={{ scaleX: w }} transition={{ duration: 0.9, delay: 0.3 + i * 0.06, ease }} />
                  </div>
                  <span className={`text-right font-mono ${pos ? 'text-coral' : 'text-teal'}`}>{pos ? '+' : ''}{c.contribution.toFixed(2)}</span>
                </div>
              )
            })}
          </div>
        </div>
      </div>
    </motion.div>
  )
}
