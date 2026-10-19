import { createContext, useCallback, useContext, useEffect, useState, ReactNode } from 'react'
import { get, getToken, setToken, setUnauthorizedHandler, post, errMsg } from './api'

type Ctx = {
  user: any
  projects: any[]
  project: any | null
  projectId: string | null
  setProjectId: (id: string) => void
  refreshProjects: () => Promise<void>
  refreshProject: () => Promise<void>
  login: (email: string, password: string, register: boolean) => Promise<void>
  logout: () => void
  toast: (msg: string, kind?: 'ok' | 'err') => void
  canEdit: boolean
  canAdmin: boolean
}

const AppCtx = createContext<Ctx>(null as any)
export const useApp = () => useContext(AppCtx)

const PID_KEY = 'automlops.project'
const ROLE = { viewer: 1, ml_engineer: 2, admin: 3, owner: 4 } as Record<string, number>

export function AppProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<any>(null)
  const [ready, setReady] = useState(false)
  const [projects, setProjects] = useState<any[]>([])
  const [projectId, setPid] = useState<string | null>(localStorage.getItem(PID_KEY))
  const [project, setProject] = useState<any>(null)
  const [toasts, setToasts] = useState<{ id: number; msg: string; kind: string }[]>([])

  const toast = useCallback((msg: string, kind: 'ok' | 'err' = 'ok') => {
    const id = Date.now() + Math.random()
    setToasts((t) => [...t, { id, msg, kind }])
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), kind === 'err' ? 7000 : 3500)
  }, [])

  const logout = useCallback(() => {
    setToken(null)
    setUser(null)
    setProjects([])
    setProject(null)
  }, [])

  useEffect(() => {
    setUnauthorizedHandler(logout)
    if (!getToken()) return setReady(true)
    get('/auth/me').then(setUser).catch(() => setToken(null)).finally(() => setReady(true))
  }, [logout])

  const refreshProjects = useCallback(async () => {
    const list = await get('/projects')
    setProjects(list)
    setPid((cur) => (cur && list.some((p: any) => p.id === cur) ? cur : list[0]?.id ?? null))
  }, [])

  const refreshProject = useCallback(async () => {
    if (!projectId) return setProject(null)
    try {
      setProject(await get(`/projects/${projectId}`))
    } catch (e) {
      setProject(null)
    }
  }, [projectId])

  useEffect(() => {
    if (user) refreshProjects().catch((e) => toast(errMsg(e), 'err'))
  }, [user, refreshProjects, toast])
  useEffect(() => {
    if (projectId) localStorage.setItem(PID_KEY, projectId)
    refreshProject()
  }, [projectId, refreshProject])

  const login = async (email: string, password: string, register: boolean) => {
    const r = await post(register ? '/auth/register' : '/auth/login', { email, password })
    setToken(r.token)
    setUser(r.user)
  }

  const role = project?.role || 'viewer'
  const value: Ctx = {
    user, projects, project, projectId, setProjectId: setPid, refreshProjects, refreshProject, login, logout, toast,
    canEdit: ROLE[role] >= 2, canAdmin: ROLE[role] >= 3,
  }
  if (!ready) return <div className="center muted">Loading…</div>
  return (
    <AppCtx.Provider value={value}>
      {children}
      <div className="toasts">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>{t.msg}</div>
        ))}
      </div>
    </AppCtx.Provider>
  )
}
