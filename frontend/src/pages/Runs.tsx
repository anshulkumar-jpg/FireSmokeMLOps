import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useApp } from '../app'
import { errMsg, fmt, get, post, uuid, when } from '../api'
import { Badge, Card, Confirm, Empty, NoProject, Progress, Tabs, usePoll } from '../components/ui'

export default function Runs() {
  const { projectId } = useApp()
  const [tab, setTab] = useState('new')
  if (!projectId) return <NoProject />
  return (
    <>
      <div className="page-h"><div><h1>Test Runs</h1><div className="muted">Launch and monitor evaluation jobs — one isolated job per model × dataset pair</div></div></div>
      <Tabs value={tab} onChange={setTab} tabs={[{ key: 'new', label: 'New evaluation run' }, { key: 'batches', label: 'Batches' }, { key: 'runs', label: 'All runs' }]} />
      {tab === 'new' && <NewRun projectId={projectId} onLaunched={() => setTab('batches')} />}
      {tab === 'batches' && <Batches projectId={projectId} />}
      {tab === 'runs' && <RunList projectId={projectId} />}
    </>
  )
}

function NewRun({ projectId, onLaunched }: { projectId: string; onLaunched: () => void }) {
  const { toast, canEdit, project } = useApp()
  const models = usePoll(() => get(`/projects/${projectId}/model-versions`), [projectId])
  const datasets = usePoll(() => get(`/projects/${projectId}/dataset-versions?status=valid`), [projectId])
  const [sel, setSel] = useState<Set<string>>(new Set())
  const [dsel, setDsel] = useState<Set<string>>(new Set())
  const [mode, setMode] = useState<'matrix' | 'pairs'>('matrix')
  const [pairs, setPairs] = useState<Set<string>>(new Set())
  const [s, setS] = useState<any>({ image_size: 640, operating_confidence: 0.25, confidence_threshold: 0.001, nms_iou_threshold: 0.7, device: 'auto', batch_size: 16, max_run_seconds: 3600, protocol_version: '1.0', benchmark: false, deterministic: true })
  const [meta, setMeta] = useState({ tags: '', notes: '', group: '', priority: 0 })
  const [est, setEst] = useState<any>(null)
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)

  const usable = (models.data || []).filter((m: any) => m.enabled && m.load_status === 'loaded' && m.status !== 'rejected')
  const body = useMemo(() => {
    const b: any = { project_id: projectId, overrides: { ...s, image_size: Number(s.image_size) }, tags: meta.tags.split(',').map((t) => t.trim()).filter(Boolean), notes: meta.notes, group: meta.group || null, priority: Number(meta.priority) }
    if (mode === 'pairs') b.pairs = [...pairs].map((p) => { const [m, d] = p.split('|'); return { model_version_id: m, dataset_version_id: d } })
    else { b.model_version_ids = [...sel]; b.dataset_version_ids = [...dsel] }
    return b
  }, [projectId, s, meta, mode, pairs, sel, dsel])
  const n = mode === 'pairs' ? pairs.size : sel.size * dsel.size
  useEffect(() => {
    if (n === 0) return setEst(null)
    const t = setTimeout(() => post(`/projects/${projectId}/evaluation-estimate`, body).then(setEst).catch(() => setEst(null)), 250)
    return () => clearTimeout(t)
  }, [body, n, projectId])

  const toggle = (set: Set<string>, setter: any, id: string) => { const x = new Set(set); x.has(id) ? x.delete(id) : x.add(id); setter(x) }
  const launch = async (confirmed = false) => {
    setBusy(true)
    try {
      const r = await post('/evaluation-batches', { ...body, confirm: confirmed, idempotency_key: uuid() })
      toast(`Batch created: ${r.counts.total} jobs queued`)
      onLaunched()
    } catch (e: any) {
      if (e.status === 409 && e.detail?.confirm_required) setConfirm(true)
      else toast(errMsg(e), 'err')
    } finally { setBusy(false); setConfirm(false) }
  }
  const set = (k: string) => (e: any) => setS({ ...s, [k]: e.target.type === 'checkbox' ? e.target.checked : e.target.value })
  const mlist = usable
  return (
    <div className="stack">
      <div className="grid g2">
        <Card title="1 · Select models" actions={<span className="muted small">{sel.size}/{mlist.length} selected</span>}>
          {mlist.length === 0 && <Empty>No enabled, loaded models. Register one in Models.</Empty>}
          {mlist.map((m: any) => <label key={m.id} className="check"><input type="checkbox" checked={sel.has(m.id)} onChange={() => toggle(sel, setSel, m.id)} />{m.name} · {m.version} <Badge status={m.status} /></label>)}
        </Card>
        <Card title="2 · Select test datasets" actions={<><span className="muted small">{dsel.size}/{(datasets.data || []).length} selected</span>
          <button className="btn sm" onClick={() => setDsel(new Set((datasets.data || []).map((d: any) => d.id)))}>All</button><button className="btn sm" onClick={() => setDsel(new Set())}>None</button></>}>
          {(datasets.data || []).length === 0 && <Empty>No valid datasets. Upload one in Test Datasets.</Empty>}
          <div className="grid g2">{(datasets.data || []).map((d: any) => <label key={d.id} className="check"><input type="checkbox" checked={dsel.has(d.id)} onChange={() => toggle(dsel, setDsel, d.id)} />{d.name} {d.version} <span className="muted small">({d.image_count} img)</span></label>)}</div>
        </Card>
      </div>
      <Card title="3 · Evaluation settings">
        <div className="form cols">
          <label>Image size<select value={s.image_size} onChange={set('image_size')}>{[320, 416, 640, 960, 1280].map((v) => <option key={v}>{v}</option>)}</select></label>
          <label>Operating-point confidence<input type="number" step="0.01" min="0" max="1" value={s.operating_confidence} onChange={set('operating_confidence')} /></label>
          <label>Collection confidence (mAP / curves)<input type="number" step="0.001" min="0" max="1" value={s.confidence_threshold} onChange={set('confidence_threshold')} /></label>
          <label>NMS IoU threshold<input type="number" step="0.05" min="0" max="1" value={s.nms_iou_threshold} onChange={set('nms_iou_threshold')} /></label>
          <label>Execution device<select value={s.device} onChange={set('device')}><option value="auto">Automatic</option><option value="gpu">GPU</option><option value="cpu">CPU</option></select></label>
          <label>Batch size<input type="number" min="1" value={s.batch_size} onChange={set('batch_size')} /></label>
          <label>Protocol version<input value={s.protocol_version} onChange={set('protocol_version')} /></label>
          <label>Max run duration (s)<input type="number" min="10" value={s.max_run_seconds} onChange={set('max_run_seconds')} /></label>
          <label>Tags (comma separated)<input value={meta.tags} onChange={(e) => setMeta({ ...meta, tags: e.target.value })} /></label>
          <label>Experiment group<input value={meta.group} onChange={(e) => setMeta({ ...meta, group: e.target.value })} /></label>
          <label>Queue priority (−10…10)<input type="number" min="-10" max="10" value={meta.priority} onChange={(e) => setMeta({ ...meta, priority: e.target.value as any })} /></label>
          <label>Notes<input value={meta.notes} onChange={(e) => setMeta({ ...meta, notes: e.target.value })} /></label>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <label className="check"><input type="checkbox" checked={s.deterministic} onChange={set('deterministic')} />Deterministic settings</label>
          <label className="check"><input type="checkbox" checked={s.benchmark} onChange={set('benchmark')} />Batch-size / inference-speed benchmark</label>
        </div>
        <div className="muted small" style={{ marginTop: 6 }}>Precedence: project defaults → model overrides → these run overrides. The resolved configuration is stored as an immutable snapshot with every run. Fixed operating-point metrics (P/R/F1 @ {s.operating_confidence}) are reported separately from best-F1 metrics; mAP does not depend on the operating confidence.</div>
      </Card>
      <Card title="4 · Evaluation matrix">
        <div className="row">
          <label className="check"><input type="radio" checked={mode === 'matrix'} onChange={() => setMode('matrix')} />Every selected model × every selected dataset</label>
          <label className="check"><input type="radio" checked={mode === 'pairs'} onChange={() => setMode('pairs')} />Only explicitly selected model–dataset pairs</label>
        </div>
        {mode === 'pairs' && (
          <div className="tbl-wrap" style={{ marginTop: 8 }}><table><thead><tr><th>Model \ Dataset</th>{(datasets.data || []).map((d: any) => <th key={d.id}>{d.name}</th>)}</tr></thead>
            <tbody>{mlist.map((m: any) => <tr key={m.id}><td>{m.name} {m.version}</td>{(datasets.data || []).map((d: any) => <td key={d.id}><input type="checkbox" checked={pairs.has(`${m.id}|${d.id}`)} onChange={() => toggle(pairs, setPairs, `${m.id}|${d.id}`)} aria-label={`${m.name} on ${d.name}`} /></td>)}</tr>)}</tbody></table></div>
        )}
        <div className="row between" style={{ marginTop: 12 }}>
          <div><b style={{ fontSize: 22 }}>{n}</b> estimated evaluation job(s) {est && <span className="muted small">· {est.images_total} images in total · excludes retries; duration depends on dataset size, resolution, model size and GPU throughput</span>}</div>
          <button className="btn primary" disabled={!canEdit || n === 0 || busy || (est?.problems?.length > 0)} onClick={() => launch(false)}>Launch evaluation</button>
        </div>
        {est?.problems?.length > 0 && est.problems.map((p: any, i: number) => <div key={i} className="alert error">{p.reason}</div>)}
        {!canEdit && <div className="alert warning">Your role cannot launch evaluations.</div>}
      </Card>
      {confirm && <Confirm text={`This batch contains ${n} jobs (more than ${est?.large_batch_threshold ?? 20}). Start it?`} onYes={() => launch(true)} onNo={() => setConfirm(false)} />}
    </div>
  )
}

function Batches({ projectId }: { projectId: string }) {
  const { toast, canEdit } = useApp()
  const { data, reload } = usePoll(() => get(`/projects/${projectId}/evaluation-batches`), [projectId], 2000)
  const [open, setOpen] = useState<string | null>(null)
  const detail = usePoll(() => (open ? get(`/evaluation-batches/${open}`) : Promise.resolve(null)), [open], 2000)
  return (
    <div className="stack">
      {(data || []).length === 0 && <Empty>No batches yet.</Empty>}
      {(data || []).map((b: any) => {
        const c = b.counts, done = c.completed + c.failed + c.cancelled
        return (
          <Card key={b.id} title={<>Batch {b.id.slice(0, 8)} <Badge status={b.status} /> {b.tags.map((t: string) => <span key={t} className="tag">{t}</span>)}</>}
            actions={<><span className="muted small">{when(b.created_at)} · {b.trigger}</span>
              {canEdit && ['queued', 'running'].includes(b.status) && <button className="btn sm danger" onClick={() => post(`/evaluation-batches/${b.id}/cancel`).then(() => { toast('Cancelling batch'); reload() }).catch((e) => toast(errMsg(e), 'err'))}>Cancel</button>}
              <button className="btn sm" onClick={() => setOpen(open === b.id ? null : b.id)}>{open === b.id ? 'Hide' : 'Jobs'}</button></>}>
            <div className="row"><div style={{ width: 260 }}><Progress value={(done / Math.max(1, c.total)) * 100} label={`${done}/${c.total} jobs`} /></div>
              <span className="small">{c.completed} completed · {c.running} running · {c.queued} queued · <span style={{ color: c.failed ? 'var(--err)' : undefined }}>{c.failed} failed</span> · {c.cancelled} cancelled</span></div>
            {b.status === 'partial' && <div className="alert warning" style={{ marginTop: 8 }}>Partial completion: {c.completed} succeeded, {c.failed + c.cancelled} did not. Review the failed jobs below.</div>}
            {open === b.id && detail.data && <RunsTable runs={detail.data.runs} onChange={reload} />}
          </Card>
        )
      })}
    </div>
  )
}

function RunList({ projectId }: { projectId: string }) {
  const [status, setStatus] = useState('')
  const { data, reload } = usePoll(() => get(`/projects/${projectId}/runs?limit=200${status ? `&status=${status}` : ''}`), [projectId, status], 3000)
  return (
    <Card title="Runs" actions={<select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="status filter"><option value="">All statuses</option>{['queued', 'validating', 'running_inference', 'calculating_metrics', 'completed', 'failed', 'cancelled'].map((s) => <option key={s}>{s}</option>)}</select>}>
      {(data || []).length === 0 ? <Empty>No runs.</Empty> : <RunsTable runs={data || []} onChange={reload} />}
    </Card>
  )
}

export function RunsTable({ runs, onChange }: { runs: any[]; onChange: () => void }) {
  const { toast, canEdit } = useApp()
  const nav = useNavigate()
  const act = async (path: string, ok: string) => { try { await post(path); toast(ok); onChange() } catch (e) { toast(errMsg(e), 'err') } }
  return (
    <div className="tbl-wrap"><table>
      <thead><tr><th>Run</th><th>Model</th><th>Dataset</th><th>Status</th><th>Progress</th><th className="num">mAP50–95</th><th className="num">Recall</th><th>Retries</th><th /></tr></thead>
      <tbody>{runs.map((r) => (
        <tr key={r.id} className="clickable" onClick={() => nav(`/runs/${r.id}`)}>
          <td>#{r.experiment_number}</td><td>{r.model_name} {r.model_version}</td><td>{r.dataset_name} {r.dataset_version}</td>
          <td><Badge status={r.cancel_requested && !['completed', 'failed', 'cancelled'].includes(r.status) ? 'cancelling' : r.status} />{r.error && <div className="small" style={{ color: 'var(--err)' }}>{r.error.kind}</div>}</td>
          <td style={{ minWidth: 130 }}>{['validating', 'running_inference', 'calculating_metrics'].includes(r.status) ? <Progress value={r.progress?.total ? (r.progress.done / r.progress.total) * 100 : 5} label={`${r.progress?.phase?.replace(/_/g, ' ')} ${r.progress?.done || 0}/${r.progress?.total || 0}`} /> : <span className="muted small">{r.progress?.phase}</span>}</td>
          <td className="num">{fmt(r.summary?.map50_95)}</td><td className="num">{fmt(r.summary?.recall_fixed)}</td><td>{r.retry_count || 0}</td>
          <td onClick={(e) => e.stopPropagation()}>{canEdit && (['queued', 'validating', 'running_inference', 'calculating_metrics'].includes(r.status) ? <button className="btn sm" onClick={() => act(`/runs/${r.id}/cancel`, 'Cancellation requested')}>Cancel</button> : ['failed', 'cancelled'].includes(r.status) ? <button className="btn sm" onClick={() => act(`/runs/${r.id}/retry`, 'Retry queued')}>Retry</button> : null)}</td>
        </tr>))}</tbody>
    </table></div>
  )
}
