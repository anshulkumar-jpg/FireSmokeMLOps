export class ApiError extends Error {
  status: number
  detail: any
  constructor(status: number, detail: any) {
    super(typeof detail === 'string' ? detail : detail?.error || JSON.stringify(detail))
    this.status = status
    this.detail = detail
  }
}

const TOKEN_KEY = 'automlops.token'
export const getToken = () => localStorage.getItem(TOKEN_KEY)
export const setToken = (t: string | null) => (t ? localStorage.setItem(TOKEN_KEY, t) : localStorage.removeItem(TOKEN_KEY))

let onUnauthorized: () => void = () => {}
export const setUnauthorizedHandler = (fn: () => void) => (onUnauthorized = fn)

export async function api<T = any>(path: string, opts: { method?: string; body?: any; form?: FormData } = {}): Promise<T> {
  const headers: Record<string, string> = {}
  const t = getToken()
  if (t) headers['Authorization'] = `Bearer ${t}`
  let body: any
  if (opts.form) body = opts.form
  else if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(opts.body)
  }
  const res = await fetch(`/api/v1${path}`, { method: opts.method || (body ? 'POST' : 'GET'), headers, body })
  if (res.status === 401) onUnauthorized()
  const text = await res.text()
  let data: any = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = text
  }
  if (!res.ok) {
    let detail = data?.detail ?? data
    if (Array.isArray(detail)) detail = detail.map((d: any) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ')
    throw new ApiError(res.status, detail)
  }
  return data as T
}

export const get = <T = any>(p: string) => api<T>(p)
export const post = <T = any>(p: string, body?: any) => api<T>(p, { method: 'POST', body: body ?? {} })
export const put = <T = any>(p: string, body?: any) => api<T>(p, { method: 'PUT', body })
export const patch = <T = any>(p: string, body?: any) => api<T>(p, { method: 'PATCH', body })
export const del = <T = any>(p: string) => api<T>(p, { method: 'DELETE' })

/** Multipart upload with progress and retry (3 attempts, exponential backoff). */
export function upload(path: string, form: FormData, onProgress?: (pct: number) => void, retries = 2): Promise<any> {
  const attempt = (n: number): Promise<any> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `/api/v1${path}`)
      const t = getToken()
      if (t) xhr.setRequestHeader('Authorization', `Bearer ${t}`)
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(Math.round((e.loaded / e.total) * 100))
      xhr.onload = () => {
        let data: any = null
        try {
          data = JSON.parse(xhr.responseText)
        } catch {
          data = xhr.responseText
        }
        if (xhr.status >= 200 && xhr.status < 300) return resolve(data)
        let detail = data?.detail ?? data
        if (Array.isArray(detail)) detail = detail.map((d: any) => d.msg).join('; ')
        reject(new ApiError(xhr.status, detail))
      }
      xhr.onerror = () => {
        if (n < retries) setTimeout(() => attempt(n + 1).then(resolve, reject), 1000 * 2 ** n)
        else reject(new ApiError(0, 'Network error during upload'))
      }
      xhr.send(form)
    })
  return attempt(0)
}

export const fmt = (v: any, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : typeof v === 'number' ? (Number.isInteger(v) && Math.abs(v) > 99 ? String(v) : v.toFixed(d)) : String(v))
export const pct = (v: any, d = 1) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(d)}%`)
export const when = (s?: string) => (s ? new Date(s).toLocaleString() : '—')
export const errMsg = (e: any) => (e instanceof ApiError ? (typeof e.detail === 'string' ? e.detail : e.detail?.error ? `${e.detail.error}${e.detail.problems ? ': ' + e.detail.problems.map((p: any) => p.reason).join('; ') : ''}` : e.message) : String(e?.message || e))

export const uuid = () => (typeof crypto !== 'undefined' && (crypto as any).randomUUID ? crypto.randomUUID() : 'k' + Date.now().toString(36) + Math.random().toString(36).slice(2))
