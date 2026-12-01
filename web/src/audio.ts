// Gapless A/B player: all tracks share one timeline; switching tracks keeps the position.

export class ABPlayer {
  ctx = new AudioContext()
  buffers = new Map<string, AudioBuffer>()
  gains = new Map<string, number>()
  private src: AudioBufferSourceNode | null = null
  private gain = this.ctx.createGain()
  private startedAt = 0
  private offset = 0
  active = ''
  playing = false
  levelMatch = true
  onEnded: () => void = () => {}

  constructor() {
    this.gain.connect(this.ctx.destination)
  }

  async load(id: string, url: string) {
    const data = await (await fetch(url)).arrayBuffer()
    const buf = await this.ctx.decodeAudioData(data)
    this.buffers.set(id, buf)
    this.gains.set(id, 1 / Math.max(rms(buf), 1e-4))
    if (!this.active) this.active = id
  }

  get duration() {
    return this.buffers.get(this.active)?.duration ?? 0
  }

  get time() {
    return this.playing ? Math.min(this.ctx.currentTime - this.startedAt, this.duration) : this.offset
  }

  private applyGain() {
    // Level matching to a common RMS so "louder" doesn't masquerade as "better".
    const g = this.levelMatch ? 0.08 * (this.gains.get(this.active) ?? 1) : 1
    this.gain.gain.setTargetAtTime(Math.min(g, 20), this.ctx.currentTime, 0.01)
  }

  play(at = this.time) {
    const buf = this.buffers.get(this.active)
    if (!buf) return
    this.stopSource()
    if (at >= buf.duration - 0.01) at = 0
    this.applyGain()
    const s = this.ctx.createBufferSource()
    s.buffer = buf
    s.connect(this.gain)
    s.onended = () => {
      if (this.src === s) {
        this.playing = false
        this.offset = 0
        this.onEnded()
      }
    }
    void this.ctx.resume()
    s.start(0, at)
    this.src = s
    this.startedAt = this.ctx.currentTime - at
    this.playing = true
  }

  pause() {
    this.offset = this.time
    this.stopSource()
    this.playing = false
  }

  seek(t: number) {
    if (this.playing) this.play(t)
    else this.offset = t
  }

  select(id: string) {
    if (id === this.active || !this.buffers.has(id)) return
    const t = this.time
    this.active = id
    if (this.playing) this.play(t)
    else this.applyGain()
  }

  setLevelMatch(on: boolean) {
    this.levelMatch = on
    this.applyGain()
  }

  private stopSource() {
    if (this.src) {
      this.src.onended = null
      try { this.src.stop() } catch { /* already stopped */ }
      this.src = null
    }
  }
}

function rms(buf: AudioBuffer) {
  const d = buf.getChannelData(0)
  let s = 0
  for (let i = 0; i < d.length; i++) s += d[i] * d[i]
  return Math.sqrt(s / d.length)
}
