import { ReactNode, useEffect, useRef, useState } from 'react'
import * as echarts from 'echarts'

export function Chart({ option, height = 300, onClick }: { option: any; height?: number; onClick?: (p: any) => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const inst = useRef<echarts.ECharts | null>(null)
  useEffect(() => {
    if (!ref.current) return
    inst.current = echarts.init(ref.current)
    const ro = new ResizeObserver(() => inst.current?.resize())
    ro.observe(ref.current)
    return () => {
      ro.disconnect()
      inst.current?.dispose()
    }
  }, [])
  useEffect(() => {
    inst.current?.setOption({ animation: false, textStyle: { fontFamily: 'inherit' }, ...option }, true)
    if (onClick) {
      inst.current?.off('click')
      inst.current?.on('click', onClick)
    }
  }, [option, onClick])
  return <div ref={ref} style={{ height, width: '100%' }} />
}

export const PALETTE = ['#2563eb', '#dc2626', '#059669', '#d97706', '#7c3aed', '#0891b2', '#db2777', '#4b5563', '#65a30d', '#ea580c']

export function Badge({ status }: { status: string }) {
  const kind = ({ completed: 'ok', valid: 'ok', approved: 'ok', loaded: 'ok', ready: 'ok', production: 'ok',
    failed: 'err', invalid: 'err', rejected: 'err', critical: 'err', error: 'err', partial: 'warn', cancelled: 'warn',
    deprecated: 'warn', warning: 'warn', queued: 'muted', pending: 'muted', uploaded: 'muted', info: 'muted',
    validating: 'run', running: 'run', running_inference: 'run', calculating_metrics: 'run', cancelling: 'warn' } as any)[status] || 'muted'
  return <span className={`badge ${kind}`}>{status.replace(/_/g, ' ')}</span>
}

export function Card({ title, actions, children, className = '' }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-h">
          <h3>{title}</h3>
          <div className="row">{actions}</div>
        </header>
      )}
      {children}
    </section>
  )
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="stat card">
      <div className="muted small">{label}</div>
      <div className="stat-v">{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  )
}

export function Modal({ title, onClose, children, wide }: { title: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const h = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [onClose])
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className={`modal ${wide ? 'wide' : ''}`} role="dialog" aria-label={title}>
        <header className="card-h">
          <h3>{title}</h3>
          <button className="btn ghost" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <div className="modal-b">{children}</div>
      </div>
    </div>
  )
}

export function Progress({ value, label }: { value: number; label?: string }) {
  return (
    <div className="progress" title={label}>
      <div style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
      {label && <span>{label}</span>}
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>
}

export function Tabs({ tabs, value, onChange }: { tabs: { key: string; label: string }[]; value: string; onChange: (k: string) => void }) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t.key} role="tab" aria-selected={value === t.key} className={value === t.key ? 'active' : ''} onClick={() => onChange(t.key)}>
          {t.label}
        </button>
      ))}
    </div>
  )
}

export function usePoll<T>(fn: () => Promise<T>, deps: any[], ms = 0): { data: T | null; error: string | null; reload: () => void; loading: boolean } {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [tick, setTick] = useState(0)
  useEffect(() => {
    let alive = true
    let timer: any
    const run = async () => {
      try {
        const r = await fn()
        if (alive) {
          setData(r)
          setError(null)
        }
      } catch (e: any) {
        if (alive) setError(e?.message || String(e))
      } finally {
        if (alive) setLoading(false)
        if (alive && ms) timer = setTimeout(run, ms)
      }
    }
    setLoading(true)
    run()
    return () => {
      alive = false
      clearTimeout(timer)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick])
  return { data, error, reload: () => setTick((t) => t + 1), loading }
}

export function Confirm({ text, onYes, onNo, danger, confirmWord }: { text: string; onYes: () => void; onNo: () => void; danger?: boolean; confirmWord?: string }) {
  const [typed, setTyped] = useState('')
  return (
    <Modal title="Please confirm" onClose={onNo}>
      <p>{text}</p>
      {confirmWord && (
        <input autoFocus placeholder={`Type "${confirmWord}" to confirm`} value={typed} onChange={(e) => setTyped(e.target.value)} />
      )}
      <div className="row end" style={{ marginTop: 16 }}>
        <button className="btn" onClick={onNo}>Cancel</button>
        <button className={`btn ${danger ? 'danger' : 'primary'}`} disabled={!!confirmWord && typed !== confirmWord} onClick={onYes}>Confirm</button>
      </div>
    </Modal>
  )
}

export function NoProject() {
  return <Empty>Create or select a project first (Projects menu).</Empty>
}

export function downloadUrl(url: string) {
  const a = document.createElement('a')
  a.href = url
  a.download = ''
  document.body.appendChild(a)
  a.click()
  a.remove()
}
