import { MotionConfig, motion, useMotionValue, useReducedMotion, useSpring } from 'framer-motion'
import { StrictMode, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import { Footer, Hero, Nav, Pipeline, Ticker } from './components/Sections'
import Studio from './components/Studio'
import Performance from './components/Performance'

function CursorGlow() {
  const reduce = useReducedMotion()
  const fine = typeof matchMedia !== 'undefined' && matchMedia('(pointer: fine)').matches
  if (reduce || !fine) return null
  return <Glow />
}

function Glow() {
  const x = useMotionValue(-500), y = useMotionValue(-500)
  const sx = useSpring(x, { stiffness: 120, damping: 20 }), sy = useSpring(y, { stiffness: 120, damping: 20 })
  useEffect(() => {
    const m = (e: PointerEvent) => { x.set(e.clientX - 300); y.set(e.clientY - 300) }
    window.addEventListener('pointermove', m)
    return () => window.removeEventListener('pointermove', m)
  }, [x, y])
  return <motion.div style={{ x: sx, y: sy }} className="pointer-events-none fixed left-0 top-0 z-0 h-[600px] w-[600px] rounded-full bg-[radial-gradient(circle,rgba(15,155,142,.07),transparent_60%)]" />
}

function App() {
  return (
    <MotionConfig reducedMotion="user">
    <div className="grain relative">
      <CursorGlow />
      <Nav />
      <main className="relative z-10">
        <Hero />
        <Ticker />
        <Pipeline />
        <Studio />
        <Performance />
      </main>
      <Footer />
    </div>
    </MotionConfig>
  )
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
