import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Float, MeshDistortMaterial, PerformanceMonitor, Sparkles } from '@react-three/drei'
import { useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { useReducedMotionPref, useVisible } from './useVisible'

/* Perf notes (vs. the first version):
 *  - no post-processing pass (bloom + chromatic aberration + vignette re-rendered the full frame
 *    3 extra times; on a light page bloom only washes the scene out anyway)
 *  - satellites use a standard material, not `transmission` (which renders the scene twice)
 *  - distort sphere detail 64 -> 28 (82k -> 16k triangles, same silhouette at this size)
 *  - particles 4200 -> 2600, DPR capped at 1.5 and dropped to 1 when the GPU struggles
 *  - render loop stops when the hero is scrolled out of view or the tab is hidden */

function ParticleHelix({ count = 2600 }) {
  const ref = useRef<THREE.Points>(null!)
  const [positions, colors] = useMemo(() => {
    const p = new Float32Array(count * 3)
    const c = new Float32Array(count * 3)
    const teal = new THREE.Color('#0f9b8e'), coral = new THREE.Color('#e8553f'), peach = new THREE.Color('#e9a184'), soft = new THREE.Color('#9fb3c2')
    for (let i = 0; i < count; i++) {
      const arm = i % 3
      const t = Math.random()
      const r = 2.2 + t * 4.2 + Math.random() * 0.5
      const a = t * Math.PI * 4 + (arm * Math.PI * 2) / 3 + Math.random() * 0.35
      p[i * 3] = Math.cos(a) * r
      p[i * 3 + 1] = (Math.random() - 0.5) * (0.6 + t * 1.6)
      p[i * 3 + 2] = Math.sin(a) * r
      const col = arm === 0 ? teal : arm === 1 ? coral : peach
      const mix = col.clone().lerp(soft, Math.random() * 0.35)
      c.set([mix.r, mix.g, mix.b], i * 3)
    }
    return [p, c]
  }, [count])
  useFrame((_, dt) => { ref.current.rotation.y += dt * 0.05 })
  return (
    <points ref={ref} rotation={[0.42, 0, 0.12]}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
        <bufferAttribute attach="attributes-color" args={[colors, 3]} />
      </bufferGeometry>
      <pointsMaterial size={0.034} vertexColors transparent opacity={0.8} depthWrite={false} sizeAttenuation />
    </points>
  )
}

function Core() {
  const shell = useRef<THREE.Mesh>(null!)
  const inner = useRef<THREE.Mesh>(null!)
  const rings = useRef<THREE.Group>(null!)
  useFrame((s, dt) => {
    shell.current.rotation.x += dt * 0.08
    shell.current.rotation.y -= dt * 0.12
    inner.current.rotation.y += dt * 0.2
    rings.current.rotation.z += dt * 0.15
    rings.current.rotation.x = Math.sin(s.clock.elapsedTime * 0.3) * 0.3
  })
  return (
    <group>
      <Float speed={1.6} rotationIntensity={0.4} floatIntensity={0.8}>
        <mesh ref={inner}>
          <icosahedronGeometry args={[1.25, 28]} />
          <MeshDistortMaterial color="#f07a63" emissive="#7a1d14" emissiveIntensity={0.35} roughness={0.22} metalness={0.1} distort={0.42} speed={2.2} />
        </mesh>
        <mesh ref={shell} scale={1.85}>
          <icosahedronGeometry args={[1, 2]} />
          <meshBasicMaterial color="#0f9b8e" wireframe transparent opacity={0.32} />
        </mesh>
      </Float>
      <group ref={rings}>
        {[2.5, 2.95, 3.5].map((r, i) => (
          <mesh key={r} rotation={[Math.PI / 2 + i * 0.35, i * 0.6, 0]}>
            <torusGeometry args={[r, 0.008 + i * 0.002, 8, 160]} />
            <meshBasicMaterial color={i === 1 ? '#e8553f' : '#0f9b8e'} transparent opacity={0.7 - i * 0.15} />
          </mesh>
        ))}
      </group>
      <Satellites />
    </group>
  )
}

function Satellites() {
  const g = useRef<THREE.Group>(null!)
  const items = useMemo(() => Array.from({ length: 9 }, (_, i) => ({
    r: 2.6 + (i % 3) * 0.7, a: (i / 9) * Math.PI * 2, y: ((i * 37) % 10) / 10 - 0.5, s: 0.08 + (i % 4) * 0.035,
  })), [])
  useFrame((s, dt) => {
    g.current.children.forEach((m, i) => {
      const it = items[i]
      const a = it.a + s.clock.elapsedTime * (0.18 + (i % 3) * 0.05)
      m.position.set(Math.cos(a) * it.r, it.y * 1.6 + Math.sin(a * 2) * 0.2, Math.sin(a) * it.r)
      m.rotation.x += dt * 0.6; m.rotation.y += dt * 0.78
    })
  })
  return (
    <group ref={g}>
      {items.map((it, i) => (
        <mesh key={i} scale={it.s}>
          {i % 2 ? <boxGeometry /> : <octahedronGeometry />}
          <meshStandardMaterial color={i % 3 === 0 ? '#e8553f' : '#bfece6'} roughness={0.2} metalness={0.1} emissive={i % 3 === 0 ? '#e8553f' : '#0f9b8e'} emissiveIntensity={0.35} transparent opacity={0.92} />
        </mesh>
      ))}
    </group>
  )
}

function Rig() {
  const { camera, pointer } = useThree()
  useFrame(() => {
    camera.position.x += (pointer.x * 1.1 - camera.position.x) * 0.03
    camera.position.y += (pointer.y * 0.7 + 0.4 - camera.position.y) * 0.03
    camera.lookAt(0, 0, 0)
  })
  return null
}

export default function HeroScene() {
  const wrap = useRef<HTMLDivElement>(null)
  const visible = useVisible(wrap)
  const reduce = useReducedMotionPref()
  const [dpr, setDpr] = useState(1.5)
  const [ready, setReady] = useState(false)
  return (
    <div ref={wrap} className="h-full w-full transition-opacity duration-1000 ease-out" style={{ opacity: ready ? 1 : 0 }}>
      {/* reduced motion: draw one still frame on demand instead of a 60 fps loop */}
      <Canvas frameloop={!visible ? 'never' : reduce ? 'demand' : 'always'} camera={{ position: [0, 0.4, 8.2], fov: 42 }} dpr={[1, dpr]}
        onCreated={() => requestAnimationFrame(() => setReady(true))}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}>
        <PerformanceMonitor flipflops={3} onDecline={() => setDpr(1)} onIncline={() => setDpr(1.5)} onFallback={() => setDpr(1)} />
        <ambientLight intensity={0.9} />
        <pointLight position={[4, 3, 4]} intensity={70} color="#fff1ea" />
        <pointLight position={[-5, -2, -3]} intensity={45} color="#5fd3c6" />
        <group position={[1.1, 0, 0]}><Core /></group>
        <ParticleHelix />
        <Sparkles count={80} scale={[14, 7, 8]} size={2.4} speed={0.35} color="#e8553f" opacity={0.45} />
        <Rig />
      </Canvas>
    </div>
  )
}
