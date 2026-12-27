import { type RefObject, useEffect, useState } from 'react'

/** True while the element is on screen and the tab is visible. Canvases use it to stop their
 *  render loop entirely (frameloop="never") when scrolled away, instead of drawing 60 fps
 *  into a canvas nobody can see. */
export function useVisible(ref: RefObject<HTMLElement | null>, rootMargin = '120px') {
  const [inView, setInView] = useState(false)
  const [tabVisible, setTabVisible] = useState(() => typeof document === 'undefined' || !document.hidden)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const io = new IntersectionObserver(([e]) => setInView(e.isIntersecting), { rootMargin })
    io.observe(el)
    return () => io.disconnect()
  }, [ref, rootMargin])
  useEffect(() => {
    const f = () => setTabVisible(!document.hidden)
    document.addEventListener('visibilitychange', f)
    return () => document.removeEventListener('visibilitychange', f)
  }, [])
  return inView && tabVisible
}

/** prefers-reduced-motion, live. */
const RM = typeof matchMedia !== 'undefined' ? matchMedia('(prefers-reduced-motion: reduce)') : null

export function useReducedMotionPref() {
  const q = RM
  const [r, setR] = useState(() => !!q?.matches)
  useEffect(() => {
    if (!q) return
    const f = () => setR(q.matches)
    q.addEventListener('change', f)
    return () => q.removeEventListener('change', f)
  }, [q])
  return r
}
