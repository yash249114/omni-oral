import { Canvas, useFrame } from '@react-three/fiber'
import { Float, PerformanceMonitor } from '@react-three/drei'
import { useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { useReducedMotionPref, useVisible } from './useVisible'

/** 3D rendering of the paper's four blocks. `active` = index of the running stage (-1 idle, 4 = done). */
const NODES: [number, number, number][] = [[-4.2, 0.5, 0], [-1.4, -0.4, 0.6], [1.4, 0.6, -0.4], [4.2, -0.2, 0]]
const COLORS = ['#0f9b8e', '#7c5cf0', '#d4900a', '#e8553f']
const IDLE = new THREE.Color('#c9d1db')

function Node({ i, active }: { i: number; active: number }) {
  const ref = useRef<THREE.Mesh>(null!)
  const mat = useRef<THREE.MeshStandardMaterial>(null!)
  const on = active === i || active >= 4 || active === -1
  const running = active === i
  // allocated once, not per frame (the old version created a Vector3 every frame per node)
  const tmp = useMemo(() => ({ scale: new THREE.Vector3(1, 1, 1), color: new THREE.Color(COLORS[i]), base: new THREE.Color(COLORS[i]) }), [i])
  useFrame((s, dt) => {
    ref.current.rotation.x += dt * (running ? 1.6 : 0.25)
    ref.current.rotation.y += dt * (running ? 2.2 : 0.35)
    const target = running ? 0.85 + Math.sin(s.clock.elapsedTime * 8) * 0.3 : on ? 0.3 : 0.02
    mat.current.emissiveIntensity += (target - mat.current.emissiveIntensity) * 0.1
    tmp.color.copy(on ? tmp.base : IDLE)
    mat.current.color.lerp(tmp.color, 0.1)
    const sc = running ? 1.18 : 1
    ref.current.scale.lerp(tmp.scale.set(sc, sc, sc), 0.1)
  })
  const geo = [
    <torusKnotGeometry key="a" args={[0.5, 0.16, 110, 14]} />,
    <boxGeometry key="b" args={[0.95, 0.95, 0.95, 4, 4, 4]} />,
    <octahedronGeometry key="c" args={[0.75, 0]} />,
    <icosahedronGeometry key="d" args={[0.72, 1]} />,
  ][i]
  return (
    <Float speed={2} floatIntensity={0.6} rotationIntensity={0.2}>
      <group position={NODES[i]}>
        <mesh ref={ref}>
          {geo}
          <meshStandardMaterial ref={mat} color={COLORS[i]} emissive={COLORS[i]} emissiveIntensity={0.3} roughness={0.35} metalness={0.2} wireframe={i === 1} flatShading={i === 2 || i === 3} />
        </mesh>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[1.05, 0.01, 6, 90]} />
          <meshBasicMaterial color={COLORS[i]} transparent opacity={on ? 0.7 : 0.18} />
        </mesh>
      </group>
    </Float>
  )
}

function Beam({ from, to, color, live }: { from: number[]; to: number[]; color: string; live: boolean }) {
  const pts = useRef<THREE.Points>(null!)
  const N = 70
  const curve = useMemo(() => {
    const a = new THREE.Vector3(...from), b = new THREE.Vector3(...to)
    const m = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0, 0.9, 0.4))
    return new THREE.QuadraticBezierCurve3(a, m, b)
  }, [from, to])
  const offsets = useMemo(() => Float32Array.from({ length: N }, () => Math.random()), [])
  const positions = useMemo(() => new Float32Array(N * 3), [])
  const p = useMemo(() => new THREE.Vector3(), [])
  const line = useMemo(() => new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(curve.getPoints(60)),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.35 }),
  ), [curve, color])
  useFrame((s) => {
    const sp = live ? 0.55 : 0.12
    for (let i = 0; i < N; i++) {
      curve.getPoint((offsets[i] + s.clock.elapsedTime * sp) % 1, p)  // write into a reused vector
      positions[i * 3] = p.x; positions[i * 3 + 1] = p.y; positions[i * 3 + 2] = p.z
    }
    pts.current.geometry.attributes.position.needsUpdate = true
  })
  return (
    <group>
      <primitive object={line} />
      <points ref={pts}>
        <bufferGeometry><bufferAttribute attach="attributes-position" args={[positions, 3]} /></bufferGeometry>
        <pointsMaterial color={color} size={live ? 0.08 : 0.05} transparent opacity={0.9} depthWrite={false} />
      </points>
    </group>
  )
}

export default function PipelineScene({ active = -1 }: { active?: number }) {
  const wrap = useRef<HTMLDivElement>(null)
  const visible = useVisible(wrap)
  const reduce = useReducedMotionPref()
  const [dpr, setDpr] = useState(1.5)
  const [ready, setReady] = useState(false)
  return (
    <div ref={wrap} className="h-full w-full transition-opacity duration-700 ease-out" style={{ opacity: ready ? 1 : 0 }}>
      <Canvas frameloop={!visible ? 'never' : reduce ? 'demand' : 'always'} camera={{ position: [0, 0.8, 8.5], fov: 45 }} dpr={[1, dpr]}
        onCreated={() => requestAnimationFrame(() => setReady(true))}
        gl={{ alpha: true, antialias: true, powerPreference: 'high-performance' }}>
        <PerformanceMonitor flipflops={3} onDecline={() => setDpr(1)} onIncline={() => setDpr(1.5)} onFallback={() => setDpr(1)} />
        <ambientLight intensity={1.1} />
        <pointLight position={[0, 4, 5]} intensity={45} />
        {NODES.map((_, i) => <Node key={i} i={i} active={active} />)}
        {/* image path: seg -> encoder -> fusion ; metadata path: xgb -> fusion */}
        <Beam from={NODES[0]} to={NODES[1]} color={COLORS[0]} live={active === 0 || active === 1} />
        <Beam from={NODES[1]} to={NODES[3]} color={COLORS[1]} live={active === 1 || active === 3} />
        <Beam from={NODES[2]} to={NODES[3]} color={COLORS[2]} live={active === 2 || active === 3} />
      </Canvas>
    </div>
  )
}
