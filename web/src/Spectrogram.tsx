import { useEffect, useRef, useState } from 'react'

export type Spec = { w: number; h: number; fmin: number; fmax: number; data: string }

// Perceptual dark->bright ramp (approximates "magma").
const STOPS = [
  [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129],
  [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191],
]
const LUT = Array.from({ length: 256 }, (_, i) => {
  const p = (i / 255) * (STOPS.length - 1)
  const a = STOPS[Math.floor(p)], b = STOPS[Math.min(Math.ceil(p), STOPS.length - 1)], f = p % 1
  return a.map((v, k) => Math.round(v + (b[k] - v) * f))
})

type Props = {
  spec: Spec
  duration: number
  time: number
  selection?: [number, number] | null
  onSeek: (t: number) => void
  onSelect?: (range: [number, number] | null) => void
}

export function Spectrogram({ spec, duration, time, selection, onSeek, onSelect }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [drag, setDrag] = useState<[number, number] | null>(null)

  useEffect(() => {
    const c = canvas.current!
    c.width = spec.w
    c.height = spec.h
    const bytes = Uint8Array.from(atob(spec.data), (ch) => ch.charCodeAt(0))
    const img = c.getContext('2d')!.createImageData(spec.w, spec.h)
    for (let i = 0; i < bytes.length; i++) {
      const [r, g, b] = LUT[bytes[i]]
      img.data.set([r, g, b, 255], i * 4)
    }
    c.getContext('2d')!.putImageData(img, 0, 0)
  }, [spec])

  const tAt = (e: React.PointerEvent) => {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
    return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * duration
  }

  const shown = drag ?? selection
  const pct = (t: number) => `${(t / duration) * 100}%`
  const ticks = [100, 300, 1000, 3000, 10000].filter((f) => f > spec.fmin && f < spec.fmax)
  const yPct = (f: number) => (1 - Math.log(f / spec.fmin) / Math.log(spec.fmax / spec.fmin)) * 100

  return (
    <div
      className="spec"
      onPointerDown={(e) => {
        if (onSelect && e.shiftKey) {
          const t = tAt(e)
          setDrag([t, t])
          e.currentTarget.setPointerCapture(e.pointerId)
        } else onSeek(tAt(e))
      }}
      onPointerMove={(e) => drag && setDrag([drag[0], tAt(e)])}
      onPointerUp={() => {
        if (!drag || !onSelect) return
        const [a, b] = [Math.min(...drag), Math.max(...drag)]
        onSelect(b - a > 0.1 ? [a, b] : null)
        setDrag(null)
      }}
    >
      <canvas ref={canvas} />
      {ticks.map((f) => (
        <span key={f} className="tick" style={{ top: `${yPct(f)}%` }}>
          {f >= 1000 ? `${f / 1000}k` : f}
        </span>
      ))}
      {shown && <div className="sel" style={{ left: pct(Math.min(...shown)), width: pct(Math.abs(shown[1] - shown[0])) }} />}
      <div className="playhead" style={{ left: pct(time) }} />
    </div>
  )
}
