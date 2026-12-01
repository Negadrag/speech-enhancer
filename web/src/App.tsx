import { useCallback, useEffect, useRef, useState } from 'react'
import { ABPlayer } from './audio'
import { Spectrogram, type Spec } from './Spectrogram'
import './App.css'

type Preset = { name: string; params: Record<string, unknown>; available: boolean }
type Track = { id: string; label: string; url: string; spec: Spec; log?: string[]; seconds?: number }
type Job = { job: string; name: string; sr: number; duration: number }

const DESCRIPTIONS: Record<string, string> = {
  'dsp-light': 'Gentle Wiener filter',
  dsp: 'Log-MMSE suppression',
  'dsp-strong': 'Strong suppression + gate',
  spectral: 'Classic spectral subtraction',
  radio: 'Radio: 4 kHz low-pass + strong',
  ai: 'DeepFilterNet 3 (AI)',
  hybrid: 'Light Wiener → DeepFilterNet',
}
const ORDER = ['ai', 'hybrid', 'radio', 'dsp', 'dsp-strong', 'dsp-light', 'spectral']

export default function App() {
  const player = useRef<ABPlayer>(null!)
  if (!player.current) player.current = new ABPlayer()
  const p = player.current

  const [presets, setPresets] = useState<Preset[]>([])
  const [chosen, setChosen] = useState<Set<string>>(new Set(['ai', 'radio', 'dsp']))
  const [job, setJob] = useState<Job | null>(null)
  const [tracks, setTracks] = useState<Track[]>([])
  const [active, setActive] = useState('')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [levelMatch, setLevelMatch] = useState(true)
  const [noise, setNoise] = useState<[number, number] | null>(null)
  const [floor, setFloor] = useState<number | null>(null)
  const [lowpass, setLowpass] = useState<number | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/api/presets').then((r) => r.json()).then((ps: Preset[]) =>
      setPresets(ps.sort((a, b) => ORDER.indexOf(a.name) - ORDER.indexOf(b.name))))
  }, [])

  useEffect(() => {
    let raf = 0
    const tick = () => { setTime(p.time); raf = requestAnimationFrame(tick) }
    raf = requestAnimationFrame(tick)
    p.onEnded = () => setPlaying(false)
    return () => cancelAnimationFrame(raf)
  }, [p])

  const select = useCallback((id: string) => { p.select(id); setActive(p.active) }, [p])
  const toggle = useCallback(() => {
    if (p.playing) p.pause(); else p.play()
    setPlaying(p.playing)
  }, [p])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return
      if (e.code === 'Space') { e.preventDefault(); toggle() }
      const n = parseInt(e.key)
      if (n >= 1 && n <= tracks.length) select(tracks[n - 1].id)
      if (e.key === 'ArrowLeft') p.seek(Math.max(0, p.time - 2))
      if (e.key === 'ArrowRight') p.seek(p.time + 2)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [tracks, toggle, select, p])

  async function upload(file: File) {
    setError('')
    setBusy(`Loading ${file.name}…`)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const r = await fetch('/api/upload', { method: 'POST', body: fd })
      if (!r.ok) throw new Error((await r.json()).detail)
      const j = await r.json()
      p.pause(); setPlaying(false)
      p.buffers.clear(); p.active = ''
      const url = `/api/audio/${j.job}/input`
      await p.load('input', url)
      setJob(j)
      setNoise(null)
      setTracks([{ id: 'input', label: 'Original', url, spec: j.spectrogram }])
      setActive('input')
      p.seek(0)
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy('')
    }
  }

  async function processAll() {
    if (!job) return
    setError('')
    for (const name of ORDER.filter((n) => chosen.has(n))) {
      setBusy(`Running ${name}…`)
      try {
        const r = await fetch('/api/process', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            job: job.job, preset: name, gain_floor_db: floor, lowpass_hz: lowpass,
            noise_start: noise?.[0] ?? null, noise_end: noise?.[1] ?? null,
          }),
        })
        if (!r.ok) throw new Error(`${name}: ${(await r.json()).detail}`)
        const o = await r.json()
        await p.load(o.id, o.url)
        const tag = [floor != null && `${floor} dB`, lowpass && `LP ${lowpass}`, noise && 'noise sel'].filter(Boolean).join(', ')
        setTracks((t) => [...t, { id: o.id, label: name + (tag ? ` (${tag})` : ''), url: o.url, spec: o.spectrogram, log: o.log, seconds: o.seconds }])
      } catch (e) {
        setError(String(e))
      }
    }
    setBusy('')
  }

  const remove = (id: string) => {
    setTracks((t) => t.filter((x) => x.id !== id))
    if (active === id) select('input')
  }

  const fmt = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`

  return (
    <div
      className="app"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) void upload(f) }}
    >
      <header>
        <h1>Speech Enhancer</h1>
        <label className="file">
          {job ? 'Open another file' : 'Open audio file'}
          <input type="file" accept="audio/*,.wav,.flac,.mp3,.ogg" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
        </label>
        {job && <span className="meta">{job.name} · {job.duration.toFixed(1)} s · {job.sr / 1000} kHz</span>}
      </header>

      {!job && <div className="drop">Drop a noisy recording here (WAV, FLAC, MP3, OGG)</div>}

      {job && (
        <>
          <section className="controls">
            <div className="presets">
              {presets.map((ps) => (
                <label key={ps.name} className={ps.available ? '' : 'disabled'} title={ps.available ? '' : 'AI model not installed'}>
                  <input type="checkbox" disabled={!ps.available} checked={chosen.has(ps.name)}
                    onChange={(e) => {
                      const s = new Set(chosen)
                      if (e.target.checked) s.add(ps.name); else s.delete(ps.name)
                      setChosen(s)
                    }} />
                  <b>{ps.name}</b> <span>{DESCRIPTIONS[ps.name] ?? ''}</span>
                </label>
              ))}
            </div>
            <div className="knobs">
              <label>
                Suppression floor {floor == null ? '(preset)' : `${floor} dB`}
                <input type="range" min={-40} max={-6} step={1} value={floor ?? -20}
                  onChange={(e) => setFloor(Number(e.target.value))} />
                {floor != null && <button className="link" onClick={() => setFloor(null)}>reset</button>}
              </label>
              <label>
                Low-pass
                <select value={lowpass ?? ''} onChange={(e) => setLowpass(e.target.value ? Number(e.target.value) : null)}>
                  <option value="">preset</option>
                  <option value="3400">3.4 kHz (phone/radio)</option>
                  <option value="4000">4 kHz</option>
                  <option value="7000">7 kHz</option>
                </select>
              </label>
              <div className="noise">
                Noise profile: {noise ? `${fmt(noise[0])}–${fmt(noise[1])}` : 'automatic'}
                {noise && <button className="link" onClick={() => setNoise(null)}>clear</button>}
                <small>Shift-drag on the original to mark a stretch with no speech</small>
              </div>
              <button className="primary" disabled={!!busy || chosen.size === 0} onClick={processAll}>
                {busy || `Process ${chosen.size} preset${chosen.size === 1 ? '' : 's'}`}
              </button>
            </div>
          </section>

          <section className="transport">
            <button onClick={toggle}>{playing ? '❚❚ Pause' : '▶ Play'}</button>
            <span className="time">{fmt(time)} / {fmt(job.duration)}</span>
            <label><input type="checkbox" checked={levelMatch} onChange={(e) => { setLevelMatch(e.target.checked); p.setLevelMatch(e.target.checked) }} /> Level-match tracks</label>
            <span className="hint">Space play/pause · 1–9 switch track while playing · ←/→ skip 2 s · click to seek</span>
          </section>

          {error && <div className="error">{error}</div>}

          <section className="tracks">
            {tracks.map((t, i) => (
              <div key={t.id} className={`track ${active === t.id ? 'active' : ''}`}>
                <div className="track-head" onClick={() => select(t.id)}>
                  <span className="key">{i + 1}</span>
                  <b>{t.label}</b>
                  {t.seconds != null && <span className="meta">{t.seconds.toFixed(2)} s</span>}
                  {t.log && <span className="log" title={t.log.join('\n')}>{t.log.join(' → ')}</span>}
                  <span className="spacer" />
                  <a href={t.url} download onClick={(e) => e.stopPropagation()}>Download</a>
                  {t.id !== 'input' && <button className="link" onClick={(e) => { e.stopPropagation(); remove(t.id) }}>✕</button>}
                </div>
                <Spectrogram
                  spec={t.spec}
                  duration={job.duration}
                  time={time}
                  selection={t.id === 'input' ? noise : null}
                  onSelect={t.id === 'input' ? setNoise : undefined}
                  onSeek={(s) => { select(t.id); p.seek(s) }}
                />
              </div>
            ))}
          </section>
        </>
      )}
    </div>
  )
}
