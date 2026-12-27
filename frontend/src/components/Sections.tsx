import { motion, useScroll, useTransform } from 'framer-motion'
import { ArrowDown, ArrowUpRight, Brain, Fingerprint, Layers, ScanFace } from 'lucide-react'
import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { getHealth } from '../lib/api'
import MountWhenNear from '../three/MountWhenNear'
import { ease, Eyebrow, Magnetic, Reveal, SceneSkeleton, SplitText, Spotlight } from './ui'

const HeroScene = lazy(() => import('../three/HeroScene'))
const PipelineScene = lazy(() => import('../three/PipelineScene'))

export function Nav() {
  const [health, setHealth] = useState<{ model_loaded: boolean } | null>(null)
  useEffect(() => { getHealth().then(setHealth) }, [])
  const { scrollY } = useScroll()
  const bg = useTransform(scrollY, [0, 120], ['rgba(246,244,240,0)', 'rgba(246,244,240,0.72)'])
  return (
    <motion.header style={{ backgroundColor: bg }} className="fixed inset-x-0 top-0 z-50 border-b border-transparent backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
        <a href="#top" className="flex items-center gap-2.5">
          <span className="relative h-7 w-7 rounded-full bg-[radial-gradient(circle_at_35%_30%,#ffd2c2,#e8553f_50%,#0f9b8e)] shadow-[0_0_20px_rgba(232,85,63,.5)]" />
          <span className="font-medium tracking-tight">OMNI<span className="text-mute">·</span>Oral</span>
        </a>
        <nav className="hidden gap-8 text-sm text-fg/60 md:flex">
          {[['Pipeline', '#pipeline'], ['Studio', '#studio'], ['Performance', '#performance']].map(([l, h]) => <a key={h} href={h} className="transition hover:text-fg">{l}</a>)}
        </nav>
        <div className="flex items-center gap-2 rounded-full border border-line px-3 py-1.5 font-mono text-[11px] text-fg/70">
          <span className={`h-1.5 w-1.5 rounded-full ${health?.model_loaded ? 'animate-pulse bg-teal shadow-[0_0_8px_#0f9b8e]' : 'bg-amber'}`} />
          {health?.model_loaded ? 'model online' : health ? 'model not trained' : 'api offline'}
        </div>
      </div>
    </motion.header>
  )
}

export function Hero() {
  const ref = useRef<HTMLElement>(null)
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start start', 'end start'] })
  const y = useTransform(scrollYProgress, [0, 1], [0, 220])
  const o = useTransform(scrollYProgress, [0, 0.8], [1, 0])
  const s = useTransform(scrollYProgress, [0, 1], [1, 1.15])
  return (
    <section id="top" ref={ref} className="relative h-[100svh] min-h-[720px] overflow-hidden">
      <div className="grid-bg absolute inset-0" />
      <motion.div style={{ scale: s, opacity: o }} className="absolute inset-0 md:left-[28%]">
        <MountWhenNear margin="0px" fallback={<SceneSkeleton label="Loading hero scene" />}>
          <Suspense fallback={<SceneSkeleton label="Loading hero scene" />}><HeroScene /></Suspense>
        </MountWhenNear>
      </motion.div>
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-r from-paper via-paper/70 to-transparent" />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-paper to-transparent" />

      <motion.div style={{ y, opacity: o }} className="relative mx-auto flex h-full max-w-7xl flex-col justify-center px-6 pt-16">
        <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2, duration: 0.8 }}
          className="mb-8 inline-flex w-fit items-center gap-2 rounded-full border border-line bg-fg/[0.03] px-3 py-1.5 text-xs text-fg/70 backdrop-blur">
          <span className="rounded-full bg-coral px-2 py-0.5 font-mono text-[10px] text-paper">NEW</span> Early-fusion multimodal deep learning for OPMD screening
        </motion.div>
        <h1 className="max-w-4xl font-display text-[13vw] leading-[0.92] tracking-tight md:text-[7.6rem]">
          <SplitText text="See the lesion." delay={0.3} /><br />
          <SplitText text="Read the patient." delay={0.5} /><br />
          <SplitText text="Decide earlier." delay={0.7} className="italic text-peach" />
        </h1>
        <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.2, duration: 1 }} className="mt-8 max-w-lg text-lg text-fg/60">
          OMNI-Oral fuses a smartphone photo of the oral cavity with age, sex and habit risk factors, the way a clinician does, to flag potentially malignant disorders before they become cancer.
        </motion.p>
        <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 1.4, duration: 0.8, ease }} className="mt-10 flex flex-wrap gap-3">
          <Magnetic onClick={() => document.getElementById('studio')?.scrollIntoView({ behavior: 'smooth' })}
            className="group flex items-center gap-2 rounded-full bg-fg px-6 py-3.5 font-medium text-paper shadow-[0_12px_30px_-10px_rgba(15,23,32,.45)]">
            Run a screening <ArrowUpRight size={18} className="transition-transform group-hover:-translate-y-0.5 group-hover:translate-x-0.5" />
          </Magnetic>
          <Magnetic onClick={() => document.getElementById('pipeline')?.scrollIntoView({ behavior: 'smooth' })}
            className="rounded-full border border-fg/15 px-6 py-3.5 text-fg/85 backdrop-blur transition hover:border-fg/40">See the pipeline</Magnetic>
        </motion.div>
      </motion.div>
      <motion.div animate={{ y: [0, 8, 0] }} transition={{ repeat: Infinity, duration: 2, ease: 'easeInOut' }} className="absolute bottom-8 left-1/2 -translate-x-1/2 text-mute"><ArrowDown size={18} /></motion.div>
    </section>
  )
}

export function Ticker() {
  const items = ['MobileNetV3 · ConvNeXt · DINOv2 encoders', 'Flip test-time augmentation', 'XGBoost DART risk model', 'GELU early fusion', 'Calibrated bagged ensemble', '90% conformal prediction sets', 'Uncertainty-aware referral', 'Grad-CAM · occlusion · attention maps', 'SHAP risk attribution', 'Duplicate-photo leakage audit', 'Patient-grouped cross-validation', 'PDF report + case history']
  return (
    <div className="relative overflow-hidden border-y border-line py-5">
      <div className="marquee flex w-max gap-12 whitespace-nowrap font-display text-2xl text-fg/40">
        {[...items, ...items].map((t, i) => <span key={i} className="flex items-center gap-12">{t}<span className="text-coral">✦</span></span>)}
      </div>
    </div>
  )
}

const BLOCKS = [
  { icon: ScanFace, c: '#0f9b8e', t: 'Oral-cavity segmentation', s: 'Block 1 · U-Net', d: 'A trimmed U-Net with padded convolutions and batch-norm isolates the cavity from gloves, dental tools and facial background in any orientation.' },
  { icon: Layers, c: '#7c5cf0', t: 'Visual feature encoder', s: 'Block 2 · MobileNetV3 + ConvNeXt-T + DINOv2', d: 'The paper’s MobileNetV3-Large plus two stronger frozen encoders, each read twice (flip TTA). Which encoders are served is decided on validation patients only.' },
  { icon: Fingerprint, c: '#d4900a', t: 'Risk-factor extractor', s: 'Block 3 · XGBoost DART → FC', d: 'Age, sex, smoking, alcohol and betel-quid are one-hot encoded (9-d), distilled by a DART-boosted forest and expanded to 32-d.' },
  { icon: Brain, c: '#e8553f', t: 'Multimodal classifier', s: 'Block 4 · GELU MLP', d: 'Early fusion concatenates 128 visual + 32 clinical features and learns their interactions, trained with class-weighted BCE.' },
]

export function Pipeline() {
  const [active, setActive] = useState(-1)
  return (
    <section id="pipeline" className="relative mx-auto max-w-7xl px-6 py-32">
      <Reveal>
        <Eyebrow>Architecture</Eyebrow>
        <h2 className="max-w-3xl font-display text-5xl leading-[1.02] md:text-7xl">Four blocks that think <em className="text-teal">like a clinician.</em></h2>
      </Reveal>
      <Reveal delay={0.1}>
        <div className="relative mt-10 h-[340px] md:h-[420px]">
          <MountWhenNear fallback={<SceneSkeleton label="Loading pipeline scene" />}>
            <Suspense fallback={<SceneSkeleton label="Loading pipeline scene" />}><PipelineScene active={active} /></Suspense>
          </MountWhenNear>
        </div>
      </Reveal>
      <div className="grid gap-4 md:grid-cols-4">
        {BLOCKS.map((b, i) => (
          <Reveal key={b.t} delay={i * 0.08}>
            <div onMouseEnter={() => setActive(i)} onMouseLeave={() => setActive(-1)}>
              <Spotlight className="h-full p-6 transition-transform duration-500 hover:-translate-y-1.5">
                <div className="mb-10 flex items-center justify-between">
                  <div className="grid h-11 w-11 place-items-center rounded-xl border border-line" style={{ boxShadow: `0 0 24px ${b.c}33`, color: b.c }}><b.icon size={20} /></div>
                  <span className="font-mono text-xs text-mute">0{i + 1}</span>
                </div>
                <div className="font-mono text-[10px] uppercase tracking-widest" style={{ color: b.c }}>{b.s}</div>
                <div className="mt-2 text-xl">{b.t}</div>
                <p className="mt-3 text-sm leading-relaxed text-fg/55">{b.d}</p>
              </Spotlight>
            </div>
          </Reveal>
        ))}
      </div>
    </section>
  )
}

export function Footer() {
  return (
    <footer className="relative overflow-hidden border-t border-line">
      <div className="mx-auto max-w-7xl px-6 py-20">
        <div className="font-display text-[14vw] leading-none text-fg/[0.06] md:text-[10rem]">OMNI·Oral</div>
        <div className="mt-8 grid gap-6 text-sm text-mute md:grid-cols-3">
          <p>Implementation of Devindi et al., "Multimodal Deep CNN Pipeline for AI-Assisted Early Detection of Oral Cancer", IEEE Access 12 (2024).</p>
          <p>For research and education. Outputs are probabilistic screening aids that require confirmation by a qualified clinician and histopathology.</p>
          <p className="md:text-right">FastAPI · PyTorch · timm · XGBoost<br />React · Three.js · Framer Motion</p>
        </div>
      </div>
    </footer>
  )
}
