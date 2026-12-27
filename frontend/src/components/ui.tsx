import { animate, motion, useInView, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import { type ReactNode, useEffect, useRef } from 'react'

/** One easing family for the whole UI: expo-out for entrances, a quick in-out for state changes. */
export const ease = [0.22, 1, 0.36, 1] as const
export const easeInOut = [0.65, 0, 0.35, 1] as const
export const spring = { type: 'spring', stiffness: 380, damping: 34, mass: 0.8 } as const

/* Reveal used to animate `filter: blur(8px)` on every card. Blur on a large, backdrop-filtered
 * glass card forces a full repaint every frame of the transition, which is what made the long
 * frames when several cards entered at once. Opacity + transform stay on the compositor. */
export function Reveal({ children, delay = 0, y = 24, className = '' }: { children: ReactNode; delay?: number; y?: number; className?: string }) {
  return (
    <motion.div className={className} initial={{ opacity: 0, y }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-80px' }} transition={{ duration: 0.8, delay, ease }}>
      {children}
    </motion.div>
  )
}

/** Shimmering placeholder block. */
export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={`skeleton rounded-2xl ${className}`} aria-hidden />
}

/** Placeholder shown while a 3D chunk downloads / compiles: a soft orb in the scene's colours. */
export function SceneSkeleton({ label = 'Loading 3D scene' }: { label?: string }) {
  return (
    <div className="grid h-full w-full place-items-center" role="status" aria-label={label}>
      <div className="scene-skeleton h-40 w-40 rounded-full" />
    </div>
  )
}

/** Splits a line into words that rise in with a stagger. */
export function SplitText({ text, className = '', delay = 0 }: { text: string; className?: string; delay?: number }) {
  return (
    <span className={className}>
      {text.split(' ').map((w, i) => (
        <span key={i} className="inline-block overflow-hidden pb-[0.12em] align-bottom">
          <motion.span className="inline-block" initial={{ y: '110%' }} animate={{ y: 0 }} transition={{ duration: 1, delay: delay + i * 0.06, ease }}>
            {w}&nbsp;
          </motion.span>
        </span>
      ))}
    </span>
  )
}

/** Counts up by writing textContent directly: no React re-render per animation frame. */
export function CountUp({ value, decimals = 0, suffix = '', className = '' }: { value: number; decimals?: number; suffix?: string; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const inView = useInView(ref, { once: true })
  const reduce = useReducedMotion()
  useEffect(() => {
    const el = ref.current
    if (!inView || !el) return
    if (reduce) { el.textContent = value.toFixed(decimals) + suffix; return }
    const c = animate(0, value, { duration: 1.4, ease, onUpdate: (v) => { el.textContent = v.toFixed(decimals) + suffix } })
    return () => c.stop()
  }, [inView, value, decimals, suffix, reduce])
  return <span ref={ref} className={className}>{(0).toFixed(decimals)}{suffix}</span>
}

export function Magnetic({ children, className = '', onClick, disabled }: { children: ReactNode; className?: string; onClick?: () => void; disabled?: boolean }) {
  const reduce = useReducedMotion()
  const x = useMotionValue(0), y = useMotionValue(0)
  const sx = useSpring(x, { stiffness: 200, damping: 15 }), sy = useSpring(y, { stiffness: 200, damping: 15 })
  return (
    <motion.button style={{ x: sx, y: sy }} disabled={disabled} onClick={onClick} whileTap={disabled ? undefined : { scale: 0.96 }} whileHover={disabled ? undefined : { scale: 1.015 }} transition={spring}
      onMouseMove={(e) => { if (reduce || disabled) return; const r = e.currentTarget.getBoundingClientRect(); x.set((e.clientX - r.left - r.width / 2) * 0.25); y.set((e.clientY - r.top - r.height / 2) * 0.35) }}
      onMouseLeave={() => { x.set(0); y.set(0) }} className={className}>
      {children}
    </motion.button>
  )
}

export function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <div className="mb-5 inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.22em] text-teal">
      <span className="h-px w-8 bg-teal/60" />{children}
    </div>
  )
}

/** Spotlight card: a radial highlight follows the pointer. */
export function Spotlight({ children, className = '' }: { children: ReactNode; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  return (
    <div ref={ref} className={`group relative overflow-hidden rounded-3xl glass ${className}`}
      onMouseMove={(e) => { const r = ref.current!.getBoundingClientRect(); ref.current!.style.setProperty('--mx', `${e.clientX - r.left}px`); ref.current!.style.setProperty('--my', `${e.clientY - r.top}px`) }}>
      <div className="pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-500 group-hover:opacity-100"
        style={{ background: 'radial-gradient(420px circle at var(--mx) var(--my), rgba(15,155,142,0.10), transparent 60%)' }} />
      {children}
    </div>
  )
}
