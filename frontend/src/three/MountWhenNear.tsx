import { type ReactNode, useEffect, useRef, useState } from 'react'

/** Mounts children (a WebGL canvas) only once the slot comes within `margin` of the viewport and
 *  the browser is idle, then keeps them mounted. Off-screen scenes cost nothing at load: no chunk
 *  download, no WebGL context, no shader compile competing with the hero's entrance animation. */
export default function MountWhenNear({ children, fallback, margin = '300px', className = 'h-full w-full' }:
  { children: ReactNode; fallback?: ReactNode; margin?: string; className?: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [on, setOn] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el || on) return
    const w = window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      io.disconnect()
      if (w.requestIdleCallback) w.requestIdleCallback(() => setOn(true), { timeout: 600 }); else setTimeout(() => setOn(true), 120)
    }, { rootMargin: margin })
    io.observe(el)
    return () => io.disconnect()
  }, [margin, on])
  return <div ref={ref} className={className}>{on ? children : fallback}</div>
}
