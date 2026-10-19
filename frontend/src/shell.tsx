import { useEffect, useRef, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { useApp } from './app'
import { errMsg, get, post, when } from './api'
import { Badge } from './components/ui'
import Overview from './pages/Overview'
import Projects from './pages/Projects'
import Models from './pages/Models'
import Datasets from './pages/Datasets'
import Runs from './pages/Runs'
import RunDetail from './pages/RunDetail'
import Comparisons from './pages/Comparisons'
import Analytics from './pages/Analytics'
import Reports from './pages/Reports'
import Schedules from './pages/Schedules'
import Team from './pages/Team'
import Settings from './pages/Settings'

const NAV = [
  ['/overview', 'Overview', 'Project health and recent runs'],
  ['/projects', 'Projects', 'Create and manage experiments'],
  ['/models', 'Models', 'Upload, version, and register models'],
  ['/datasets', 'Test Datasets', 'Upload ZIPs and validate labels'],
  ['/runs', 'Test Runs', 'Launch and monitor evaluation jobs'],
  ['/comparisons', 'Comparisons', 'Compare runs across datasets'],
  ['/analytics', 'Analytics', 'Metrics, curves, and error analysis'],
  ['/reports', 'Reports', 'Export PDF, CSV, and JSON'],
  ['/schedules', 'Schedules', 'Automated recurring evaluations'],
  ['/team', 'Team & Access', 'Roles, users, and permissions'],
  ['/settings', 'Settings', 'Compute, storage, alerts, gates'],
]

function Login() {
  const { login, toast } = useApp()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [reg, setReg] = useState(false)
  const [busy, setBusy] = useState(false)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    try {
      await login(email, password, reg)
    } catch (err) {
      toast(errMsg(err), 'err')
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="center">
      <form className="card login form" onSubmit={submit}>
        <div className="brand" style={{ color: 'var(--ink)' }}>
          <div className="logo" style={{ color: '#fff' }}>A</div>
          <div><b>AutoMLOps</b><small className="muted">Fire &amp; Smoke Detection Workspace</small></div>
        </div>
        <h1>{reg ? 'Create account' : 'Sign in'}</h1>
        <label>Email<input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoFocus /></label>
        <label>Password (min 8 chars)<input type="password" required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} /></label>
        <button className="btn primary" disabled={busy}>{reg ? 'Register' : 'Sign in'}</button>
        <button type="button" className="btn ghost" onClick={() => setReg(!reg)}>{reg ? 'I already have an account' : 'Create a new account'}</button>
      </form>
    </div>
  )
}

function GlobalSearch() {
  const { projectId } = useApp()
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [idx, setIdx] = useState<any[]>([])
  const [open, setOpen] = useState(false)
  const load = async () => {
    if (!projectId) return
    const [e, m, d] = await Promise.all([get(`/projects/${projectId}/experiments`), get(`/projects/${projectId}/model-versions`), get(`/projects/${projectId}/dataset-versions`)])
    setIdx([
      ...e.map((x: any) => ({ t: `Run ${x.number} · ${x.model_name} ${x.model_version}`, kind: 'experiment', to: '/comparisons', tags: (x.tags || []).join(' ') })),
      ...m.map((x: any) => ({ t: `${x.name} ${x.version}`, kind: 'model', to: '/models', tags: '' })),
      ...d.map((x: any) => ({ t: `${x.name} ${x.version}`, kind: 'dataset', to: '/datasets', tags: '' })),
    ])
  }
  const res = q.length > 0 ? idx.filter((x) => `${x.t} ${x.tags}`.toLowerCase().includes(q.toLowerCase())).slice(0, 8) : []
  return (
    <div style={{ position: 'relative' }}>
      <input className="search" placeholder="Search runs, models, datasets…" value={q} aria-label="Global search"
        onFocus={() => { setOpen(true); load() }} onBlur={() => setTimeout(() => setOpen(false), 150)} onChange={(e) => setQ(e.target.value)} />
      {open && res.length > 0 && (
        <div className="card" style={{ position: 'absolute', top: 38, width: 340, zIndex: 20, padding: 6 }}>
          {res.map((r, i) => (
            <div key={i} className="runchip" style={{ cursor: 'pointer' }} onMouseDown={() => { nav(r.to); setQ('') }}>
              <span className="tag">{r.kind}</span> {r.t}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function Bell() {
  const { projectId, toast } = useApp()
  const [alerts, setAlerts] = useState<any[]>([])
  const [open, setOpen] = useState(false)
  const load = () => projectId && get(`/projects/${projectId}/alerts`).then(setAlerts).catch(() => {})
  useEffect(() => { load(); const t = setInterval(load, 15000); return () => clearInterval(t) }, [projectId])
  const unresolved = alerts.filter((a) => !a.resolved)
  return (
    <div style={{ position: 'relative' }}>
      <button className="btn" aria-label="Notifications" onClick={() => setOpen(!open)}>🔔 {unresolved.length > 0 && <span className="badge err">{unresolved.length}</span>}</button>
      {open && (
        <div className="card" style={{ position: 'absolute', right: 0, top: 40, width: 420, maxHeight: 420, overflow: 'auto', zIndex: 30 }}>
          <div className="card-h"><h3>Notifications</h3></div>
          {unresolved.length === 0 && <div className="muted">No open alerts.</div>}
          {unresolved.slice(0, 20).map((a) => (
            <div key={a.id} className={`alert ${a.severity === 'critical' ? 'error' : a.severity === 'error' ? 'error' : 'warning'}`}>
              <div className="row between"><b>{a.kind.replace(/_/g, ' ')}</b><span className="small">{when(a.created_at)}</span></div>
              <div>{a.message}</div>
              <button className="btn sm" onClick={async () => { try { await post(`/projects/${projectId}/alerts/${a.id}/resolve`); load() } catch (e) { toast(errMsg(e), 'err') } }}>Resolve</button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export function Shell() {
  const { user, projects, projectId, setProjectId, logout, project } = useApp()
  if (!user) return <Login />
  return (
    <div className="shell">
      <aside className="side">
        <div className="brand"><div className="logo">A</div><div><b>AutoMLOps</b><small>Fire &amp; Smoke Detection</small></div></div>
        <nav className="nav">
          {NAV.map(([to, label, sub]) => (
            <NavLink key={to} to={to} className={({ isActive }) => (isActive ? 'active' : '')}>
              <span><b style={{ fontWeight: 600 }}>{label}</b><span className="sub">{sub}</span></span>
            </NavLink>
          ))}
        </nav>
        <div style={{ flex: 1 }} />
        <div className="small" style={{ padding: 8, color: '#94a3b8' }}>{user.email}<br />{project && <Badge status={project.role} />}</div>
      </aside>
      <div className="main">
        <header className="top">
          <select aria-label="Project" value={projectId || ''} onChange={(e) => setProjectId(e.target.value)}>
            {projects.length === 0 && <option value="">No projects</option>}
            {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
          <GlobalSearch />
          <div className="grow" />
          <Bell />
          <button className="btn" onClick={logout}>Sign out</button>
        </header>
        <main className="content">
          <Routes>
            <Route path="/" element={<Navigate to="/overview" replace />} />
            <Route path="/overview" element={<Overview />} />
            <Route path="/projects" element={<Projects />} />
            <Route path="/models" element={<Models />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/runs/:runId" element={<RunDetail />} />
            <Route path="/comparisons" element={<Comparisons />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/reports" element={<Reports />} />
            <Route path="/schedules" element={<Schedules />} />
            <Route path="/team" element={<Team />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}
