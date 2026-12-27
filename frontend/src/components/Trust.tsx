import { motion } from 'framer-motion'
import type { Calib, Metrics } from '../lib/api'
import { ease, Eyebrow, Reveal, Spotlight } from './ui'

const pct = (v?: number | null, d = 1) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`)
const f3 = (v?: number | null) => (v == null ? '–' : v.toFixed(3))
const ci = (c?: [number, number]) => (c ? `${c[0].toFixed(2)}–${c[1].toFixed(2)}` : '')

function Card({ title, children, className = '' }: { title: string; children: React.ReactNode; className?: string }) {
  return (
    <Spotlight className={`h-full p-7 ${className}`}>
      <div className="font-mono text-[11px] uppercase tracking-widest text-mute">{title}</div>
      <div className="mt-5">{children}</div>
    </Spotlight>
  )
}

function Reliability({ before, after }: { before: Calib; after: Calib }) {
  const S = 200
  const pts = (c: Calib) => c.curve.map((b) => `${b.conf * S},${S - b.acc * S}`).join(' ')
  return (
    <div>
      <svg viewBox={`-4 -4 ${S + 8} ${S + 8}`} className="w-full">
        {[0, 0.25, 0.5, 0.75, 1].map((g) => <g key={g}><line x1={g * S} x2={g * S} y1={0} y2={S} stroke="rgba(15,23,32,.05)" /><line y1={g * S} y2={g * S} x1={0} x2={S} stroke="rgba(15,23,32,.05)" /></g>)}
        <line x1={0} y1={S} x2={S} y2={0} stroke="rgba(15,23,32,.25)" strokeDasharray="4 4" />
        <motion.polyline points={pts(before)} fill="none" stroke="#9aa4b1" strokeWidth={2} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.4, ease }} />
        <motion.polyline points={pts(after)} fill="none" stroke="#0f9b8e" strokeWidth={2.5} initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.4, delay: 0.2, ease }} />
        {after.curve.map((b, i) => <circle key={i} cx={b.conf * S} cy={S - b.acc * S} r={2 + Math.sqrt(b.n) / 4} fill="#0f9b8e" fillOpacity={0.35} />)}
      </svg>
      <div className="mt-2 flex justify-between font-mono text-[10px] text-mute"><span>predicted probability →</span><span>↑ observed OPMD rate</span></div>
      <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
        <div className="rounded-xl border border-line p-3"><div className="text-mute"><i className="mr-1.5 inline-block h-0.5 w-3 bg-[#9aa4b1] align-middle" />raw ensemble</div><div className="mt-1 font-mono">ECE {f3(before.ece)} · Brier {f3(before.brier)}</div></div>
        <div className="rounded-xl border border-teal/30 bg-teal/5 p-3"><div className="text-teal"><i className="mr-1.5 inline-block h-0.5 w-3 bg-teal align-middle" />temperature-scaled</div><div className="mt-1 font-mono">ECE {f3(after.ece)} · Brier {f3(after.brier)}</div></div>
      </div>
    </div>
  )
}

function HBar({ label, v, max, sub, hi, delay = 0 }: { label: string; v: number; max: number; sub?: string; hi?: boolean; delay?: number }) {
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between gap-3 text-sm"><span className={hi ? 'text-fg' : 'text-fg/65'}>{label}</span><span className="shrink-0 font-mono text-xs text-mute">{sub}</span></div>
      <div className="h-2.5 overflow-hidden rounded-full bg-fg/5">
        <motion.div className="h-full origin-left rounded-full" style={{ background: hi ? 'linear-gradient(90deg,#0f9b8e,#41b8a9)' : 'rgba(15,23,32,.26)' }}
          initial={{ scaleX: 0 }} whileInView={{ scaleX: Math.max(v, 0) / max }} viewport={{ once: true }} transition={{ duration: 1.1, delay, ease }} />
      </div>
    </div>
  )
}

function Coverage({ label, v, target }: { label: string; v: number; target: number }) {
  return (
    <div>
      <div className="mb-1.5 flex justify-between text-xs"><span className="text-fg/70">{label}</span><span className={`font-mono ${v >= target - 0.03 ? 'text-teal' : 'text-amber'}`}>{pct(v)}</span></div>
      <div className="relative h-2.5 rounded-full bg-fg/5">
        <motion.div className="h-full origin-left rounded-full bg-violet" initial={{ scaleX: 0 }} whileInView={{ scaleX: v }} viewport={{ once: true }} transition={{ duration: 1.1, ease }} />
        <div className="absolute -inset-y-1 w-0.5 bg-fg/60" style={{ left: `${target * 100}%` }} title={`target ${pct(target, 0)}`} />
      </div>
    </div>
  )
}

function AdvancedPanel({ m }: { m: Metrics }) {
  const A = m.advanced
  if (!A) return null
  const au = m.dataset.leakage_audit, oof = m.cross_validation?.out_of_fold_by_site ?? []
  const cands = [...A.candidates].sort((a, b) => b.score - a.score)
  const cf = A.conformal
  return (
    <div className="mt-6 grid gap-6 lg:grid-cols-3">
      <Reveal>
        <Card title="Encoders · chosen on validation">
          <div className="space-y-3.5">
            {cands.slice(0, 6).map((c, i) => <HBar key={c.name} label={c.name} v={c.val_auc - 0.5} max={0.5} hi={c.name === A.chosen} delay={i * 0.05}
              sub={`val ${f3(c.val_auc)} · test ${f3(c.test_auc)}`} />)}
          </div>
          <p className="mt-5 text-xs leading-relaxed text-mute">Bars = validation ROC-AUC above chance. {A.members} heads in the served ensemble. Test AUC is shown only for transparency; it played no part in the choice.</p>
        </Card>
      </Reveal>
      <Reveal delay={0.08}>
        <Card title={`Conformal guarantee · ${pct(cf.target_coverage, 0)} sets`}>
          <div className="space-y-4">
            <Coverage label="All test images" v={cf.coverage} target={cf.target_coverage} />
            <Coverage label="OPMD / OCA images" v={cf.coverage_opmd} target={cf.target_coverage} />
            <Coverage label="Benign / normal images" v={cf.coverage_benign} target={cf.target_coverage} />
          </div>
          <div className="mt-5 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-xl border border-line p-3"><div className="text-mute">decisive (one class)</div><div className="mt-1 font-display text-2xl">{pct(cf.singleton_rate, 0)}</div><div className="text-mute">acc. {pct(cf.singleton_accuracy)}</div></div>
            <div className="rounded-xl border border-amber/30 bg-amber/5 p-3"><div className="text-amber">both classes → refer</div><div className="mt-1 font-display text-2xl">{pct(cf.both_rate, 0)}</div><div className="text-mute">not safe to rule out</div></div>
          </div>
          <p className="mt-4 text-xs leading-relaxed text-mute">Class-conditional split conformal, calibrated on validation patients: the set contains the true class at least {pct(cf.target_coverage, 0)} of the time for OPMD and benign cases separately.</p>
        </Card>
      </Reveal>
      <Reveal delay={0.16}>
        <Card title="Leakage audit · TTA · robustness">
          {au && <div className="rounded-xl border border-coral/30 bg-coral/5 p-4 text-xs">
            <div className="font-display text-3xl text-coral">{au.cross_split_pairs_in_naive_split}</div>
            <div className="mt-1 text-fg/75">duplicate photos straddled train and test before this audit ({au.duplicate_pairs} near-duplicate pairs under different patient ids). Now merged into one group each before splitting.</div>
          </div>}
          <div className="mt-4 space-y-2 font-mono text-xs">
            <div className="flex justify-between"><span className="text-mute">flip TTA · test AUC</span><span>{f3(A.tta.test_auc_without)} → <span className="text-teal">{f3(A.tta.test_auc_with)}</span></span></div>
            {A.robustness && <div className="flex justify-between"><span className="text-mute">degraded photos · AUC</span><span>{f3(A.robustness.clean.auc)} → {f3(A.robustness.degraded.auc)}</span></div>}
            {oof.map((o) => <div key={o.site} className="flex justify-between"><span className="text-mute">out-of-fold · {o.site} only</span><span>AUC {f3(o.auc)} · MCC {f3(o.mcc)}</span></div>)}
          </div>
          <p className="mt-4 text-xs leading-relaxed text-mute">Out-of-fold rows score every photo with a model that never saw it or its duplicates; the within-source numbers are the honest ones when sources differ in class mix.</p>
        </Card>
      </Reveal>
    </div>
  )
}

type Status = 'fixed' | 'mitigated' | 'needs data'
const BADGE: Record<Status, string> = { fixed: 'bg-teal/12 text-teal border-teal/30', mitigated: 'bg-amber/10 text-amber border-amber/30', 'needs data': 'bg-coral/10 text-coral border-coral/30' }

export default function Trust({ m }: { m: Metrics }) {
  const R = m.reliability
  if (!R) return null
  const E = m.external, CV = m.cross_validation, mk = m.clinical_markers, at = m.attention
  const loso = CV?.leave_one_site_out ?? []
  const imbMax = Math.max(...R.imbalance.results.map((r) => r.test_mcc), 0.01)
  const sel = R.uncertainty.selective
  const ledger: { lim: string; did: string; status: Status; evidence: string }[] = [
    { lim: 'Small dataset; results may not generalise', did: 'Patient-grouped 5-fold CV over all patients, patient-cluster bootstrap 95 % CIs, bagged ensemble', status: 'mitigated',
      evidence: CV ? `CV MCC ${f3(CV.summary.mcc.mean)} ± ${f3(CV.summary.mcc.sd)}` : '' },
    { lim: 'Single population / single source', did: E ? 'Unseen "site B" cohort (other camera, skin tones, ages); site column + leave-site-out split for real data'
        : 'Multi-source training with site × label balancing and metadata dropout; leave-one-site-out testing', status: 'mitigated',
      evidence: E ? `site B MCC ${f3(E.ensemble.test.mcc)} vs ${f3(E.internal_reference?.mcc)} internal`
        : loso.length ? `held-out source: ${loso.map((f) => `${f.fold.replace('site ', '').replace(' held out', '')} AUC ${f3(f.auc)}`).join(', ')} (near chance: needs data)` : '' },
    { lim: 'Class imbalance (augmentation underperformed)', did: 'Weighted BCE vs focal, balanced sampling, feature-space SMOTE, chosen on validation', status: 'fixed',
      evidence: `chosen: ${R.imbalance.results.find((r) => r.key === R.imbalance.chosen)?.name ?? R.imbalance.chosen}` },
    { lim: 'Synthetic data via GANs proposed', did: 'Feature-space SMOTE + procedural generator; no GAN (needs real images to learn from)', status: 'mitigated', evidence: 'compared in the imbalance panel' },
    { lim: 'Add clinical markers (toluidine blue, salivary biomarkers)', did: 'Two optional inputs, NaN-aware XGBoost, UI fields, real-data columns', status: 'fixed',
      evidence: mk ? `meta-only MCC ${f3(mk.results[0]?.meta_only_mcc)} → ${f3(mk.results[1]?.meta_only_mcc)} (simulated markers)` : '' },
    { lim: 'Lesion localisation / attention', did: 'Gated-attention pooling head + Grad-CAM lesion box, scored with the pointing game', status: 'mitigated',
      evidence: E?.localisation ? `pointing game: attention ${pct(E.localisation.pointing_attention, 0)}, Grad-CAM ${pct(E.localisation.pointing_gradcam, 0)}, centre ${pct(E.localisation.centre_baseline, 0)}, random ${pct(E.localisation.random_baseline, 0)}` : '' },
    { lim: 'Single-point probabilities, no confidence', did: 'Temperature-scaled ensemble, uncertainty band → "indeterminate, refer", screening threshold at ≥90 % sensitivity', status: 'fixed',
      evidence: `ECE ${f3(R.calibration.before.ece)} → ${f3(R.calibration.after.ece)}` },
    { lim: 'Clinical validation pending', did: 'Real-dataset loader + checker, external evaluation script for any labelled cohort', status: 'needs data', evidence: 'requires real patients' },
  ]

  return (
    <div className="mt-24">
      <Reveal>
        <Eyebrow>Reliability · beyond the paper</Eyebrow>
        <h3 className="max-w-3xl font-display text-4xl leading-[1.05] md:text-6xl">Calibrated, uncertain <em className="text-teal">when it should be.</em></h3>
        <p className="mt-5 max-w-2xl text-fg/60">
          A {R.ensemble.members}-model bagged ensemble{m.advanced ? ` across ${m.advanced.chosen.split(' + ').length} encoders with flip test-time augmentation and conformal prediction sets` : ''}, temperature-scaled on validation, with confidence intervals and cross-validation{E ? ' and an unseen external site' : loso.length ? ' and leave-one-site-out testing' : ''}. Every number below is on held-out data.
        </p>
      </Reveal>

      <div className="mt-10 grid grid-cols-2 gap-4 md:grid-cols-4">
        {(['accuracy', 'f1', 'mcc', 'auc'] as const).map((k, i) => (
          <Reveal key={k} delay={i * 0.05}>
            <Spotlight className="p-6">
              <div className="font-mono text-[10px] uppercase tracking-widest text-mute">Ensemble {k === 'f1' ? 'macro F1' : k === 'auc' ? 'ROC-AUC' : k.toUpperCase()}</div>
              <div className="mt-3 font-display text-4xl tabular-nums">{f3(R.ensemble.test[k] as number)}</div>
              <div className="mt-1 font-mono text-[10px] text-mute">95% CI {ci(R.ensemble.ci95[k])}</div>
              {R.single && <div className="mt-1 font-mono text-[10px] text-mute">single head {f3(R.single.test[k] as number)}</div>}
            </Spotlight>
          </Reveal>
        ))}
      </div>

      <AdvancedPanel m={m} />

      <div className="mt-6 grid gap-6 lg:grid-cols-3">
        <Reveal><Card title={`Calibration · T = ${R.ensemble.temperature.toFixed(2)}`}><Reliability before={R.calibration.before} after={R.calibration.after} /></Card></Reveal>
        <Reveal delay={0.08}>
          <Card title="Operating points (thresholds set on validation)">
            <div className="grid grid-cols-[1fr_auto_auto_auto] gap-x-4 gap-y-3 text-xs">
              <span className="text-mute" /><span className="text-mute">Sens.</span><span className="text-mute">Spec.</span><span className="text-mute">NPV</span>
              {R.operating_points.map((o) => [
                <span key={o.name + 'n'} className="text-fg/75">{o.name}<span className="block font-mono text-[10px] text-mute">thr {o.threshold.toFixed(2)}</span></span>,
                <span key={o.name + 's'} className="font-mono">{pct(o.sensitivity, 0)}</span>,
                <span key={o.name + 'p'} className="font-mono">{pct(o.specificity, 0)}</span>,
                <span key={o.name + 'v'} className="font-mono">{pct(o.npv, 0)}</span>,
              ])}
            </div>
            <p className="mt-5 text-xs leading-relaxed text-mute">Screening favours sensitivity: a missed OPMD costs more than an extra referral. The studio flags cases above the screening threshold for referral.</p>
          </Card>
        </Reveal>
        <Reveal delay={0.16}>
          <Card title="Uncertainty · refer when unsure">
            <svg viewBox="0 0 200 120" className="w-full">
              {[0.6, 0.7, 0.8, 0.9, 1].map((g) => <line key={g} x1={0} x2={200} y1={120 - (g - 0.5) * 240} y2={120 - (g - 0.5) * 240} stroke="rgba(15,23,32,.05)" />)}
              <motion.polyline fill="none" stroke="#e8553f" strokeWidth={2.5} points={sel.map((s) => `${(1 - s.coverage) * 400},${120 - (s.accuracy - 0.5) * 240}`).join(' ')}
                initial={{ pathLength: 0 }} whileInView={{ pathLength: 1 }} viewport={{ once: true }} transition={{ duration: 1.3, ease }} />
              {sel.map((s) => <circle key={s.coverage} cx={(1 - s.coverage) * 400} cy={120 - (s.accuracy - 0.5) * 240} r={3} fill="#e8553f" />)}
            </svg>
            <div className="mt-1 flex justify-between font-mono text-[10px] text-mute"><span>refer 0% →</span><span>50% most uncertain referred</span></div>
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-xl border border-line p-3"><div className="text-mute">confident cases</div><div className="mt-1 font-display text-2xl">{pct(R.uncertainty.accuracy_confident)}</div><div className="text-mute">accuracy</div></div>
              <div className="rounded-xl border border-amber/30 bg-amber/5 p-3"><div className="text-amber">flagged indeterminate ({pct(R.uncertainty.indeterminate_rate, 0)})</div><div className="mt-1 font-display text-2xl">{pct(R.uncertainty.accuracy_indeterminate)}</div><div className="text-mute">accuracy</div></div>
            </div>
          </Card>
        </Reveal>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-2">
        <Reveal>
          <Card title={`Class-imbalance strategies · test MCC (${m.advanced ? 2 : 3} seeds)`}>
            <div className="space-y-4">
              {R.imbalance.results.map((r, i) => <HBar key={r.key} label={r.name} v={r.test_mcc} max={imbMax} hi={r.key === R.imbalance.chosen} delay={i * 0.06}
                sub={`MCC ${f3(r.test_mcc)} ± ${f3(r.test_mcc_sd)} · bal.acc ${pct(r.test_balanced_acc, 0)}`} />)}
            </div>
            <p className="mt-5 text-xs text-mute">Highlighted = picked on validation MCC (test shown only for transparency).</p>
          </Card>
        </Reveal>
        {CV && (
          <Reveal delay={0.08}>
            <Card title={`${CV.k}-fold patient-grouped cross-validation`}>
              <div className="grid grid-cols-4 gap-3">
                {(['accuracy', 'f1', 'mcc', 'auc'] as const).map((k) => (
                  <div key={k} className="rounded-xl border border-line p-3">
                    <div className="font-mono text-[10px] uppercase text-mute">{k}</div>
                    <div className="mt-1 font-display text-2xl tabular-nums">{f3(CV.summary[k].mean)}</div>
                    <div className="font-mono text-[10px] text-mute">± {f3(CV.summary[k].sd)}</div>
                  </div>
                ))}
              </div>
              <div className="relative mt-6 h-16 rounded-xl bg-fg/[0.03]">
                {CV.folds.map((f, i) => (
                  <motion.div key={f.fold} title={`fold ${f.fold}: MCC ${f3(f.mcc)}`} className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-violet"
                    style={{ left: `${Math.max(f.mcc, 0) * 100}%` }} initial={{ opacity: 0, scale: 0 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }} transition={{ delay: i * 0.08, type: 'spring', stiffness: 300, damping: 20 }} />
                ))}
                <div className="absolute inset-y-2 w-0.5 bg-fg/40" style={{ left: `${CV.summary.mcc.mean * 100}%` }} />
              </div>
              <div className="mt-2 flex justify-between font-mono text-[10px] text-mute"><span>MCC 0</span><span>each dot = one fold · bar = mean</span><span>1</span></div>
              {loso.length > 0 && (
                <div className="mt-5 rounded-xl border border-coral/30 bg-coral/5 p-4 text-xs">
                  <div className="font-mono text-[10px] uppercase tracking-widest text-coral">Leave one source out · the honest number</div>
                  <div className="mt-2 grid gap-1">{loso.map((f) => <div key={f.fold} className="flex justify-between"><span className="text-fg/75">{f.fold}</span><span className="font-mono">AUC {f3(f.auc)} · MCC {f3(f.mcc)}</span></div>)}</div>
                  <p className="mt-2 leading-relaxed text-mute">Trained on the other source(s) only. Near-chance here means the sources differ in ways the model cannot bridge yet; more sources with both classes are needed.</p>
                </div>
              )}
            </Card>
          </Reveal>
        )}
      </div>

      {E && (
        <div className="mt-6 grid gap-6 lg:grid-cols-[1.3fr_1fr]">
          <Reveal>
            <Card title={`External validation · unseen site B (${E.images} images, ${E.patients} patients)`}>
              <div className="space-y-4">
                {(['accuracy', 'f1', 'mcc', 'auc'] as const).map((k, i) => {
                  const int = E.internal_reference?.[k] ?? 0, ext = (E.ensemble.test[k] as number) ?? 0
                  return (
                    <div key={k}>
                      <div className="mb-1.5 flex justify-between text-sm"><span className="text-fg/70">{k === 'f1' ? 'Macro F1' : k === 'auc' ? 'ROC-AUC' : k.toUpperCase()}</span>
                        <span className="font-mono text-xs text-mute">internal {f3(int)} · <span className="text-fg">site B {f3(ext)}</span> <span className="text-mute">[{ci(E.ensemble.ci95[k])}]</span></span></div>
                      <div className="relative h-2.5 overflow-hidden rounded-full bg-fg/5">
                        <motion.div className="absolute inset-y-0 left-0 w-full origin-left rounded-full bg-fg/15" initial={{ scaleX: 0 }} whileInView={{ scaleX: Math.max(int, 0) }} viewport={{ once: true }} transition={{ duration: 1, delay: i * 0.06, ease }} />
                        <motion.div className="absolute inset-y-0 left-0 w-full origin-left rounded-full bg-coral" initial={{ scaleX: 0 }} whileInView={{ scaleX: Math.max(ext, 0) }} viewport={{ once: true }} transition={{ duration: 1, delay: 0.2 + i * 0.06, ease }} />
                      </div>
                    </div>
                  )
                })}
              </div>
              <p className="mt-5 text-xs leading-relaxed text-mute">
                Site B was never used for training, calibration or thresholds. Its OPMD prevalence is {pct(E.opmd / E.images, 0)}, so accuracy there is inflated; compare MCC and AUC. Calibration there: ECE {f3(E.ensemble.calibration.ece)} (internal {f3(E.internal_reference?.ece)}); {pct(E.ensemble.indeterminate_rate, 0)} of cases flagged indeterminate. It is simulated, so it tests robustness to a shift we designed, not a real second population.
              </p>
            </Card>
          </Reveal>
          <Reveal delay={0.08}>
            <Card title="Lesion localisation · pointing game (site B)">
              {E.localisation ? (
                <div className="space-y-4">
                  <HBar label="Grad-CAM (ensemble)" v={E.localisation.pointing_gradcam} max={1} hi sub={pct(E.localisation.pointing_gradcam, 0)} />
                  {E.localisation.pointing_attention != null && <HBar label="Attention-pooling head" v={E.localisation.pointing_attention} max={1} sub={pct(E.localisation.pointing_attention, 0)} delay={0.08} />}
                  <HBar label="Centre of ROI (baseline)" v={E.localisation.centre_baseline} max={1} sub={pct(E.localisation.centre_baseline, 0)} delay={0.16} />
                  <HBar label="Random point (baseline)" v={E.localisation.random_baseline} max={1} sub={pct(E.localisation.random_baseline, 0)} delay={0.24} />
                  <p className="text-xs leading-relaxed text-mute">Share of {E.localisation.lesions} lesions where the hottest point of the map lands on the lesion. Learnt from image-level labels only; a trained detector would need lesion boxes.</p>
                </div>
              ) : <p className="text-sm text-mute">No lesion masks in this cohort.</p>}
              {at && <div className="mt-5 border-t border-line pt-4 text-xs text-mute">Attention vs average pooling (clean data, 3 seeds): MCC {f3(at.attention.mcc)} vs {f3(at.gap.mcc)}</div>}
            </Card>
          </Reveal>
        </div>
      )}

      {mk && (
        <Reveal>
          <div className="mt-6">
            <Card title={`Adjunct clinical markers ${mk.simulated ? '· simulated on the bundled data' : ''}`}>
              <div className="grid gap-4 md:grid-cols-2">
                {mk.results.map((r, i) => (
                  <div key={r.name} className={`rounded-2xl border p-4 ${i ? 'border-teal/30 bg-teal/5' : 'border-line'}`}>
                    <div className="text-sm">{r.name}</div>
                    <div className="mt-2 font-mono text-xs text-mute">metadata-only MCC {f3(r.meta_only_mcc)} · AUC {f3(r.meta_only_auc)}</div>
                    <div className="font-mono text-xs text-mute">full fusion MCC {f3(r.fusion_mcc)} · AUC {f3(r.fusion_auc)}</div>
                  </div>
                ))}
              </div>
              <p className="mt-4 text-xs text-mute">Available for {pct(mk.availability.toluidine_blue, 0)} (toluidine blue) and {pct(mk.availability.salivary_biomarker, 0)} (biomarker) of patients; the rest are missing and handled natively. With simulated markers the gain is partly by construction.</p>
            </Card>
          </div>
        </Reveal>
      )}

      <Reveal>
        <div className="mt-6">
          <Card title="Paper limitations (Sec. III-C) · what changed">
            <div className="divide-y divide-line">
              {ledger.map((l, i) => (
                <motion.div key={l.lim} initial={{ opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} transition={{ delay: i * 0.04, duration: 0.5, ease }}
                  className="grid gap-2 py-3.5 text-sm md:grid-cols-[1.1fr_1.6fr_auto] md:items-center md:gap-6">
                  <span className="text-fg/85">{l.lim}</span>
                  <span className="text-fg/60">{l.did}{l.evidence && <span className="block font-mono text-[11px] text-mute">{l.evidence}</span>}</span>
                  <span className={`w-fit rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider ${BADGE[l.status]}`}>{l.status}</span>
                </motion.div>
              ))}
            </div>
          </Card>
        </div>
      </Reveal>
    </div>
  )
}
