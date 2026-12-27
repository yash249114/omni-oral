import { motion } from 'framer-motion'
import { useEffect, useState } from 'react'
import { getMetrics, type Metrics } from '../lib/api'
import Trust from './Trust'
import { CountUp, ease, Eyebrow, Reveal, Skeleton, Spotlight } from './ui'

function Line({ series, colors, labels, yMax = 1 }: { series: number[][]; colors: string[]; labels: string[]; yMax?: number }) {
  const W = 420, H = 170
  const n = Math.max(...series.map((s) => s.length))
  const path = (s: number[]) => s.map((v, i) => `${i ? 'L' : 'M'}${(i / Math.max(n - 1, 1)) * W},${H - (v / yMax) * H}`).join(' ')
  return (
    <div>
      <svg viewBox={`0 -6 ${W} ${H + 12}`} className="w-full overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => <line key={g} x1={0} x2={W} y1={H - g * H} y2={H - g * H} stroke="rgba(15,23,32,.06)" />)}
        {series.map((s, i) => (
          <motion.path key={i} d={path(s)} fill="none" stroke={colors[i]} strokeWidth={2} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 2, delay: i * 0.2, ease }}
            />
        ))}
      </svg>
      <div className="mt-3 flex gap-4 text-[11px] text-mute">{labels.map((l, i) => <span key={l}><i className="mr-1.5 inline-block h-0.5 w-3 align-middle" style={{ background: colors[i] }} />{l}</span>)}</div>
    </div>
  )
}

export default function Performance() {
  const [m, setM] = useState<Metrics | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => { getMetrics().then(setM).catch(() => setFailed(true)) }, [])
  if (!m) return (
    <section id="performance" className="mx-auto max-w-7xl px-6 py-32">
      {failed ? <p className="text-mute">Model metrics will appear once the backend is trained and running.</p> : (
        <div aria-busy aria-label="Loading metrics">
          <Skeleton className="h-4 w-48" /><Skeleton className="mt-6 h-16 w-2/3" />
          <div className="mt-14 grid grid-cols-2 gap-4 md:grid-cols-5">{Array.from({ length: 5 }).map((_, i) => <Skeleton key={i} className="h-32 rounded-3xl" />)}</div>
          <div className="mt-6 grid gap-6 lg:grid-cols-[1.3fr_1fr]"><Skeleton className="h-80 rounded-3xl" /><Skeleton className="h-80 rounded-3xl" /></div>
        </div>
      )}
    </section>
  )
  const t = m.classifier.test
  const kpis = [
    { l: 'Accuracy', v: t.accuracy * 100, d: 1, s: '%' }, { l: 'Macro F1', v: t.f1 * 100, d: 1, s: '%' },
    { l: 'MCC', v: t.mcc, d: 2, s: '' }, { l: 'ROC-AUC', v: (t.auc ?? 0), d: 3, s: '' }, ...(m.segmentation.test_dice != null ? [{ l: 'Cavity Dice', v: m.segmentation.test_dice, d: 3, s: '' }] : [{ l: 'Images', v: m.dataset.images, d: 0, s: '' }]),
  ]
  const maxMcc = Math.max(...m.ablations.map((a) => a.mcc), 0.01)
  const fusionWins = m.ablations.find((a) => a.key === 'early')?.mcc === maxMcc
  const roc = t.roc ?? []
  const cm = t.confusion
  const cmMax = Math.max(...cm.flat())
  return (
    <section id="performance" className="relative mx-auto max-w-7xl px-6 py-32">
      <Reveal>
        <Eyebrow>Model performance · held-out test split</Eyebrow>
        <h2 className="max-w-3xl font-display text-5xl leading-[1.02] md:text-7xl">
          {fusionWins ? <>Two modalities <em className="text-teal">beat</em> one.</> : <>Every block, <em className="text-teal">measured.</em></>}
        </h2>
        <p className="mt-6 max-w-2xl text-lg text-fg/60">
          Trained on {m.dataset.images.toLocaleString()} images from {m.dataset.patients} patients with a patient-level 60/20/20 split.
          {m.dataset.synthetic && <> These numbers come from the bundled <span className="text-amber">procedurally generated</span> dataset, so they validate the pipeline rather than clinical accuracy. Retrain on the real dataset for meaningful figures.</>}
        </p>
      </Reveal>

      <div className="mt-14 grid grid-cols-2 gap-4 md:grid-cols-5">
        {kpis.map((k, i) => (
          <Reveal key={k.l} delay={i * 0.06}>
            <Spotlight className="p-6">
              <div className="font-mono text-[10px] uppercase tracking-widest text-mute">{k.l}</div>
              <CountUp value={k.v} decimals={k.d} suffix={k.s} className="mt-3 block font-display text-5xl tabular-nums" />
            </Spotlight>
          </Reveal>
        ))}
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1.3fr_1fr]">
        <Reveal>
          <Spotlight className="h-full p-7">
            <div className="font-mono text-[11px] uppercase tracking-widest text-mute">Ablation study · Matthews correlation</div>
            <div className="mt-6 space-y-5">
              {m.ablations.map((a, i) => {
                const best = a.key === 'early'
                return (
                  <div key={a.key}>
                    <div className="mb-2 flex items-baseline justify-between text-sm"><span className={best ? 'text-fg' : 'text-fg/65'}>{a.name}</span>
                      <span className="font-mono text-xs text-mute">F1 {(a.f1 * 100).toFixed(1)} · <span className={best ? 'text-coral' : 'text-fg'}>MCC {a.mcc.toFixed(3)}</span></span></div>
                    <div className="h-3 overflow-hidden rounded-full bg-fg/5">
                      <motion.div className="h-full origin-left rounded-full" style={{ background: best ? 'linear-gradient(90deg,#e8553f,#e0835f)' : 'rgba(15,23,32,.28)' }}
                        initial={{ scaleX: 0 }} whileInView={{ scaleX: Math.max(a.mcc, 0) / maxMcc }} viewport={{ once: true }} transition={{ duration: 1.2, delay: i * 0.08, ease }} />
                    </div>
                  </div>
                )
              })}
            </div>
          </Spotlight>
        </Reveal>

        <Reveal delay={0.1}>
          <Spotlight className="h-full p-7">
            <div className="font-mono text-[11px] uppercase tracking-widest text-mute">ROC curve · AUC {(t.auc ?? 0).toFixed(3)}</div>
            <svg viewBox="0 0 200 200" className="mt-5 w-full">
              <defs><linearGradient id="roc" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#0f9b8e" stopOpacity=".35" /><stop offset="1" stopColor="#0f9b8e" stopOpacity="0" /></linearGradient></defs>
              {[0, 50, 100, 150, 200].map((g) => <g key={g}><line x1={g} x2={g} y1={0} y2={200} stroke="rgba(15,23,32,.05)" /><line y1={g} y2={g} x1={0} x2={200} stroke="rgba(15,23,32,.05)" /></g>)}
              <line x1={0} y1={200} x2={200} y2={0} stroke="rgba(15,23,32,.2)" strokeDasharray="4 4" />
              <motion.path d={`M0,200 ${roc.map(([x, y]) => `L${x * 200},${200 - y * 200}`).join(' ')} L200,200 Z`} fill="url(#roc)" initial={{ opacity: 0 }} whileInView={{ opacity: 1 }} viewport={{ once: true }} transition={{ delay: 1, duration: 1 }} />
              <motion.path d={`M0,200 ${roc.map(([x, y]) => `L${x * 200},${200 - y * 200}`).join(' ')}`} fill="none" stroke="#0f9b8e" strokeWidth={2.5}
                initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 2, ease }} />
            </svg>
            <div className="mt-2 flex justify-between font-mono text-[10px] text-mute"><span>False-positive rate →</span><span>↑ sensitivity</span></div>
          </Spotlight>
        </Reveal>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <Reveal>
          <Spotlight className="h-full p-7">
            <div className="font-mono text-[11px] uppercase tracking-widest text-mute">Confusion matrix · fusion</div>
            <div className="mt-6 grid grid-cols-[auto_1fr_1fr] gap-2 text-xs">
              <span /><span className="text-center text-mute">pred Benign</span><span className="text-center text-mute">pred OPMD</span>
              {cm.map((row, i) => [
                <span key={`l${i}`} className="self-center pr-2 text-mute">{i ? 'OPMD' : 'Benign'}</span>,
                ...row.map((v, j) => (
                  <motion.div key={`${i}${j}`} initial={{ opacity: 0, scale: 0.8 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ delay: (i * 2 + j) * 0.1, ease }}
                    className="grid aspect-square place-items-center rounded-xl font-display text-3xl"
                    style={{ background: i === j ? `rgba(15,155,142,${0.12 + 0.5 * v / cmMax})` : `rgba(232,85,63,${0.08 + 0.5 * v / cmMax})` }}>{v}</motion.div>
                )),
              ])}
            </div>
          </Spotlight>
        </Reveal>
        <Reveal delay={0.1}>
          <Spotlight className="h-full p-7">
            <div className="mb-5 font-mono text-[11px] uppercase tracking-widest text-mute">Block 1 · U-Net Dice per epoch</div>
            {m.segmentation.history.length ? <Line series={[m.segmentation.history.map((h) => h.train_dice), m.segmentation.history.map((h) => h.val_dice)]} colors={['#7c5cf0', '#0f9b8e']} labels={['train', 'validation']} />
              : <p className="text-sm leading-relaxed text-mute">This dataset has no oral-cavity masks, so Block 1 is switched off and the whole photo is the ROI. Add a <span className="font-mono">mask</span> column to train the U-Net.</p>}
          </Spotlight>
        </Reveal>
        <Reveal delay={0.2}>
          <Spotlight className="h-full p-7">
            <div className="mb-5 font-mono text-[11px] uppercase tracking-widest text-mute">Block 4 · validation F1 / MCC</div>
            <Line series={[m.classifier.history.map((h) => h.val_f1), m.classifier.history.map((h) => Math.max(h.val_mcc, 0))]} colors={['#e0835f', '#e8553f']} labels={['val F1', 'val MCC']} />
          </Spotlight>
        </Reveal>
      </div>
      <Trust m={m} />
      <div className="mt-6 text-right font-mono text-[11px] text-mute">encoder {m.encoder.name} · ImageNet weights {m.encoder.pretrained ? 'on' : 'off'} · trained {m.trained_at} in {m.train_seconds}s on CPU</div>
    </section>
  )
}
