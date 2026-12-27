import { AnimatePresence, motion } from 'framer-motion'
import { Activity, ChevronDown, FlaskConical, ImagePlus, Loader2, RotateCcw, ScanLine, Sparkles } from 'lucide-react'
import { lazy, memo, startTransition, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import { getSamples, type Meta, predict, type Prediction, type Sample } from '../lib/api'
import Results from './Results'
import History from './History'
import { type Case, clearCases, deleteCase, listCases, newCaseId, saveCase, thumbnail } from '../lib/history'
import { ease, Eyebrow, Magnetic, Reveal, SceneSkeleton, Skeleton, spring } from './ui'

const loadPipelineScene = () => import('../three/PipelineScene')
const PipelineScene = lazy(loadPipelineScene)

const STAGES = ['Quality gate · cavity framing', 'Encoding · MobileNetV3 · ConvNeXt · DINOv2 (+ flip TTA)', 'Profiling risk factors · XGBoost DART', 'Fusion ensemble · calibration · conformal set']

function Toggle({ label, value, options, onChange }: { label: string; value: string; options: string[]; onChange: (v: string) => void }) {
  return (
    <div>
      <div className="mb-2 text-xs text-mute">{label}</div>
      <div className="relative grid rounded-xl border border-line bg-fg/[0.02] p-1" style={{ gridTemplateColumns: `repeat(${options.length},1fr)` }}>
        {options.map((o) => (
          <button key={o} type="button" onClick={() => onChange(o)} className={`relative z-10 rounded-lg py-2 text-sm transition-colors ${value === o ? 'text-paper' : 'text-fg/70 hover:text-fg'}`}>
            {value === o && <motion.span layoutId={`pill-${label}`} className="absolute inset-0 -z-10 rounded-lg bg-teal" transition={spring} />}
            {o}
          </button>
        ))}
      </div>
    </div>
  )
}

type MetaProps = { meta: Meta; setMeta: (m: Meta) => void; adjunct: boolean; setAdjunct: (b: boolean) => void; onRun: () => void; disabled: boolean; busy: boolean; hasResult: boolean; error: string | null }
/* Memoised: the analysis ticks re-render Studio four times; without memo every tick re-measured
 * all the layoutId toggle pills in this panel (forced layout on a throttled CPU = long frames). */
const MetaPanel = memo(function MetaPanel({ meta, setMeta, adjunct, setAdjunct, onRun, disabled, busy, hasResult, error }: MetaProps) {
  return (
        <Reveal delay={0.2}>
          <div className="glass flex h-full flex-col rounded-3xl p-7">
            <div className="flex items-center gap-2 text-sm text-fg/80"><Activity size={16} className="text-coral" /> Patient risk profile</div>
            <div className="mt-7">
              <div className="flex items-end justify-between">
                <span className="text-xs text-mute">Age</span>
                <span className="flex items-baseline gap-3">
                  <button type="button" onClick={() => setMeta({ ...meta, age: meta.age ? 0 : 52 })} className="rounded-full border border-line px-2.5 py-0.5 text-[11px] text-mute transition-colors hover:text-fg">{meta.age ? 'mark unknown' : 'set age'}</button>
                  <span className="font-display text-4xl">{meta.age || '–'}</span>
                </span>
              </div>
              <input type="range" min={18} max={90} value={meta.age || 52} disabled={!meta.age} aria-label="Age" onChange={(e) => setMeta({ ...meta, age: +e.target.value })} className="mt-3 w-full disabled:opacity-30" />
            </div>
            <div className="mt-6 grid gap-5">
              <Toggle label="Sex" value={meta.sex} options={['Female', 'Male', 'Unknown']} onChange={(v) => setMeta({ ...meta, sex: v })} />
              <Toggle label="Smoking" value={meta.smoking} options={['No', 'Yes', 'Unknown']} onChange={(v) => setMeta({ ...meta, smoking: v })} />
              <Toggle label="Alcohol use" value={meta.alcohol} options={['No', 'Yes', 'Unknown']} onChange={(v) => setMeta({ ...meta, alcohol: v })} />
              <Toggle label="Betel-quid chewing" value={meta.betel} options={['No', 'Yes', 'Unknown']} onChange={(v) => setMeta({ ...meta, betel: v })} />
            </div>
            <div className="mt-6 rounded-2xl border border-line">
              <button type="button" onClick={() => setAdjunct(!adjunct)} aria-expanded={adjunct} className="flex w-full items-center gap-2 px-4 py-3 text-sm text-fg/80">
                <FlaskConical size={15} className="text-violet" /> Adjunct tests <span className="text-xs text-mute">optional</span>
                <motion.span className="ml-auto text-mute" animate={{ rotate: adjunct ? 180 : 0 }} transition={spring}><ChevronDown size={16} /></motion.span>
              </button>
              <AnimatePresence initial={false}>
                {adjunct && (
                  <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.35, ease }} className="overflow-hidden">
                    <div className="grid gap-4 px-4 pb-4">
                      <Toggle label="Toluidine-blue staining" value={meta.toluidine_blue || 'Not done'} options={['Not done', 'Negative', 'Positive']}
                        onChange={(v) => setMeta({ ...meta, toluidine_blue: v === 'Not done' ? '' : v })} />
                      <label className="block">
                        <span className="mb-2 block text-xs text-mute">Salivary biomarker (e.g. IL-8, pg/mL) · leave empty if not measured</span>
                        <input type="number" min={0} inputMode="decimal" value={meta.salivary_biomarker ?? ''} placeholder="not measured"
                          onChange={(e) => setMeta({ ...meta, salivary_biomarker: e.target.value })}
                          className="w-full rounded-xl border border-line bg-fg/[0.02] px-3 py-2 font-mono text-sm outline-none transition focus:border-teal" />
                      </label>
                      <p className="text-[11px] leading-relaxed text-mute">Missing values are handled natively by the XGBoost block. On the bundled data these markers are simulated.</p>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
            <div className="mt-auto pt-8">
              <Magnetic onClick={onRun} disabled={disabled}
                className="group relative flex w-full items-center justify-center gap-3 overflow-hidden rounded-2xl bg-fg py-4 font-medium text-paper transition disabled:cursor-not-allowed disabled:opacity-40">
                <span className="absolute inset-0 -translate-x-full bg-gradient-to-r from-transparent via-teal/40 to-transparent transition-transform duration-1000 group-hover:translate-x-full" />
                {busy ? <Loader2 className="animate-spin" size={18} /> : <ScanLine size={18} />}
                {busy ? 'Analysing…' : hasResult ? 'Re-run analysis' : 'Run multimodal analysis'}
              </Magnetic>
              {error && <div className="mt-3 text-sm text-coral">{error}</div>}
            </div>
          </div>
        </Reveal>
  )
})

const SampleGrid = memo(function SampleGrid({ samples, onPick }: { samples: Sample[]; onPick: (s: Sample) => void }) {
  return (
            <div className="mt-3 grid grid-cols-5 gap-2">
              {samples.map((s, i) => (
                <motion.button key={s.id} onClick={() => onPick(s)} initial={{ opacity: 0, y: 12 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }}
                  transition={{ delay: i * 0.04, ease }} whileHover={{ y: -4 }} className="group relative aspect-square overflow-hidden rounded-xl border border-line" aria-label={`Load test case ${s.id} (${s.label})`}>
                  <img src={`/api/samples/${s.id}.png`} alt="" loading="lazy" decoding="async" className="h-full w-full object-cover transition-transform duration-700 group-hover:scale-110" />
                  <span className={`absolute bottom-1 left-1 rounded px-1.5 py-0.5 font-mono text-[9px] ${s.label === 'OPMD' ? 'bg-coral/90 text-paper' : 'bg-teal/90 text-paper'}`}>{s.label}</span>
                </motion.button>
              ))}
            </div>
  )
})

export default function Studio() {
  const [samples, setSamples] = useState<Sample[]>([])
  const [file, setFile] = useState<Blob | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [truth, setTruth] = useState<string | null>(null)
  const [meta, setMeta] = useState<Meta>({ age: 52, sex: 'Male', smoking: 'No', alcohol: 'No', betel: 'No' })
  const [stage, setStage] = useState(-1)
  const [result, setResult] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [drag, setDrag] = useState(false)
  const [adjunct, setAdjunct] = useState(false)
  const [caseId, setCaseId] = useState<string>('')
  const [ranMeta, setRanMeta] = useState<Meta | null>(null)
  const [cases, setCases] = useState<Case[]>([])
  useEffect(() => { listCases().then(setCases) }, [])
  const input = useRef<HTMLInputElement>(null)
  const resultsRef = useRef<HTMLDivElement>(null)

  useEffect(() => { getSamples().then(setSamples) }, [])
  // warm the 3D chunk while the user is still filling the form, so starting an analysis never
  // waits on a download + shader compile in the middle of the transition
  useEffect(() => {
    const w = window as Window & { requestIdleCallback?: (cb: () => void) => number }
    const go = () => { loadPipelineScene() }
    if (w.requestIdleCallback) w.requestIdleCallback(go); else setTimeout(go, 1500)
  }, [])

  const pick = (f: Blob, url: string, t: string | null = null) => { setFile(f); setPreview(url); setResult(null); setTruth(t); setError(null); setStage(-1) }
  const loadSample = async (s: Sample) => {
    const b = await fetch(`/api/samples/${s.id}.png`).then((r) => r.blob())
    pick(b, URL.createObjectURL(b), s.label)
    setMeta({ age: s.age ?? 0, sex: s.sex || 'Unknown', smoking: s.smoking || 'Unknown', alcohol: s.alcohol || 'Unknown', betel: s.betel || 'Unknown', toluidine_blue: s.toluidine_blue ?? '', salivary_biomarker: s.salivary_biomarker ?? '' })
    if (s.toluidine_blue || s.salivary_biomarker) setAdjunct(true)
  }

  const state = useRef({ file, meta, truth }); state.current = { file, meta, truth }
  const loadSampleStable = useCallback((s: Sample) => { loadSampleRef.current(s) }, [])
  const loadSampleRef = useRef(loadSample); loadSampleRef.current = loadSample
  const run = useCallback(async () => {
    const { file, meta, truth } = state.current
    if (!file) return
    setResult(null); setError(null); setStage(0)
    const tick = setInterval(() => setStage((s) => Math.min(s + 1, 3)), 650)
    try {
      const [r] = await Promise.all([predict(file, meta), new Promise((res) => setTimeout(res, 2700))])
      // low-priority render: the result panel mounts without blocking the pipeline animation
      const id = newCaseId()
      startTransition(() => { setStage(4); setResult(r); setCaseId(id); setRanMeta(meta) })
      thumbnail(r.images.input).then((thumb) => saveCase({ id, at: Date.now(), meta, result: r, truth, thumb })).then(listCases).then(setCases).catch(() => {})
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 250)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Prediction failed'); setStage(-1)
    } finally { clearInterval(tick) }
  }, [])
  const busy = stage >= 0 && stage < 4
  const openCase = useCallback(async (c: Case) => {
    const b = await fetch(c.result.images.input).then((x) => x.blob())
    setFile(b); setPreview(c.result.images.input); setTruth(c.truth); setError(null)
    setMeta(c.meta); setRanMeta(c.meta); setCaseId(c.id); setStage(4)
    startTransition(() => setResult(c.result))
    setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }), 200)
  }, [])

  return (
    <section id="studio" className="relative mx-auto max-w-7xl px-6 py-32">
      <Reveal>
        <Eyebrow>Screening studio</Eyebrow>
        <h2 className="max-w-3xl font-display text-5xl leading-[1.02] md:text-7xl">One photo. Five answers. <em className="text-peach">One decision.</em></h2>
        <p className="mt-6 max-w-xl text-lg text-fg/60">Upload a smartphone photo of the oral cavity and the patient's risk profile. Three encoders, a calibrated ensemble and a conformal guarantee answer in about a second, with a PDF report and a private case history.</p>
      </Reveal>

      <div className="mt-16 grid gap-6 lg:grid-cols-[1.15fr_1fr]">
        {/* image input */}
        <Reveal delay={0.1}>
          <div className="glass relative overflow-hidden rounded-3xl p-5">
            <div onClick={() => input.current?.click()} onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) pick(f, URL.createObjectURL(f)) }}
              className={`relative grid aspect-[4/3] cursor-pointer place-items-center overflow-hidden rounded-2xl border border-dashed transition-all duration-500 ${drag ? 'border-teal bg-teal/10' : 'border-fg/15 bg-fg/[0.025] hover:border-fg/30'}`}>
              <input ref={input} type="file" accept="image/*" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) pick(f, URL.createObjectURL(f)) }} />
              <AnimatePresence mode="wait">
                {preview ? (
                  <motion.img key={preview} src={preview} initial={{ opacity: 0, scale: 1.08 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.7, ease }} className="absolute inset-0 h-full w-full object-contain" />
                ) : (
                  <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="text-center">
                    <motion.div animate={{ y: [0, -8, 0] }} transition={{ repeat: Infinity, duration: 3 }} className="mx-auto mb-4 grid h-16 w-16 place-items-center rounded-2xl border border-line bg-fg/5"><ImagePlus className="text-teal" /></motion.div>
                    <div className="text-fg/80">Drop an oral-cavity photo</div>
                    <div className="mt-1 text-sm text-mute">or click to browse · or pick a test case below</div>
                  </motion.div>
                )}
              </AnimatePresence>
              {busy && <>
                <div className="absolute inset-0 bg-paper/40" />
                <div className="scanline absolute left-0 right-0 h-0.5 bg-teal shadow-[0_0_24px_6px_rgba(15,155,142,.6)]" />
              </>}
              {truth && <div className="absolute left-3 top-3 rounded-full bg-paper/80 px-3 py-1 font-mono text-[11px] text-fg/80 backdrop-blur">ground truth · {truth}</div>}
            </div>

            <div className="mt-5 flex items-center justify-between">
              <span className="font-mono text-[11px] uppercase tracking-widest text-mute">Held-out test cases</span>
              <span className="font-mono text-[11px] text-mute">{samples.length} available</span>
            </div>
            <SampleGrid samples={samples} onPick={loadSampleStable} />
          </div>
        </Reveal>

        {/* metadata */}
        <MetaPanel meta={meta} setMeta={setMeta} adjunct={adjunct} setAdjunct={setAdjunct} onRun={run} disabled={!file || busy} busy={busy} hasResult={!!result} error={error} />
      </div>

      {/* live pipeline */}
      <AnimatePresence>
        {(stage >= 0 || !!file) && (
          <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }} transition={{ duration: 0.7, ease }} className="overflow-hidden">
            <div className="glass mt-6 grid items-center gap-4 rounded-3xl p-5 md:grid-cols-[1.4fr_1fr]">
              <div className="h-56"><Suspense fallback={<SceneSkeleton label="Loading pipeline" />}><PipelineScene active={stage} /></Suspense></div>
              <ol className="space-y-3">
                {STAGES.map((s, i) => (
                  <li key={s} className="flex items-center gap-3 text-sm">
                    <span className={`grid h-6 w-6 place-items-center rounded-full border font-mono text-[10px] transition-all duration-500 ${stage > i ? 'border-teal bg-teal text-paper' : stage === i ? 'border-teal text-teal shadow-[0_0_16px_rgba(15,155,142,.6)]' : 'border-line text-mute'}`}>{stage > i ? '✓' : i + 1}</span>
                    <span className={`transition-colors duration-500 ${stage >= i ? 'text-fg' : 'text-mute'}`}>{s}</span>
                    {result && <span className="ml-auto font-mono text-[11px] text-mute">{[(result.timings_ms.quality ?? 0) + (result.timings_ms.segmentation ?? 0), result.timings_ms.classification, result.timings_ms.metadata, result.timings_ms.occlusion][i]?.toFixed?.(0) ?? '·'}{[(result.timings_ms.quality ?? 0), result.timings_ms.classification, result.timings_ms.metadata, result.timings_ms.occlusion][i] != null ? ' ms' : ''}</span>}
                  </li>
                ))}
              </ol>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div ref={resultsRef} className="scroll-mt-24">
        <AnimatePresence mode="wait">
          {result ? <Results key={caseId || 'r'} r={result} truth={truth} meta={ranMeta ?? meta} caseId={caseId} /> : busy ? (
            <motion.div key="sk" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.3 }} className="mt-6 grid gap-6 lg:grid-cols-[1fr_1.25fr]" aria-busy>
              <div className="glass rounded-3xl p-7"><Skeleton className="mx-auto h-56 w-56 rounded-full" /><Skeleton className="mx-auto mt-6 h-8 w-2/3" /><Skeleton className="mt-6 h-24" /></div>
              <div className="grid gap-6"><div className="glass rounded-3xl p-5"><Skeleton className="h-10" /><Skeleton className="mt-4 aspect-[16/11]" /></div><div className="glass rounded-3xl p-6"><Skeleton className="h-28" /></div></div>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
      <History cases={cases} activeId={result ? caseId : null} onOpen={openCase}
        onDelete={(id) => { deleteCase(id).then(listCases).then(setCases) }} onClear={() => { clearCases().then(() => setCases([])) }} />
      {result && (
        <div className="mt-6 flex justify-center">
          <button onClick={() => { setResult(null); setStage(-1); setFile(null); setPreview(null); setTruth(null) }} className="flex items-center gap-2 text-sm text-mute hover:text-fg"><RotateCcw size={14} /> New screening</button>
        </div>
      )}
      <p className="mt-10 flex items-center justify-center gap-2 text-center text-xs text-mute"><Sparkles size={12} /> Research prototype. Not a medical device and not a substitute for clinical examination or biopsy.</p>
    </section>
  )
}
