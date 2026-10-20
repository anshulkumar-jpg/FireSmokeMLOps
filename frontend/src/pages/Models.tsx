import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../app'
import { del, errMsg, fmt, get, patch, post, upload, when } from '../api'
import { Badge, Card, Confirm, Empty, Modal, NoProject, Progress, usePoll, downloadUrl } from '../components/ui'

export default function Models() {
  const { projectId, toast, canEdit, canAdmin, refreshProject } = useApp()
  const { data, reload } = usePoll(() => (projectId ? get(`/projects/${projectId}/models`) : Promise.resolve([])), [projectId], 4000)
  const [uploading, setUploading] = useState(false)
  const [detail, setDetail] = useState<any>(null)
  const [delV, setDelV] = useState<any>(null)
  const [delM, setDelM] = useState<any>(null)

  if (!projectId) return <NoProject />
  const act = async (fn: () => Promise<any>, ok: string) => {
    try { await fn(); toast(ok); reload(); refreshProject() } catch (e) { toast(errMsg(e), 'err') }
  }
  return (
    <>
      <div className="page-h">
        <div><h1>Models</h1><div className="muted">Model registry — immutable, checksummed versions</div></div>
        {canEdit && <div className="row">
          <button className="btn" onClick={() => act(async () => { const r = await post(`/projects/${projectId}/models/scan`); toast(`Registered ${r.registered.length}, skipped ${r.skipped.length}, errors ${r.errors.length}`) }, 'Scan complete')}>Scan models directory</button>
          <button className="btn" onClick={() => act(async () => { const r = await post(`/projects/${projectId}/models/import-config`, {}); toast(`Imported ${r.registered.length} from configs/models.yaml`) }, 'Import complete')}>Import models.yaml</button>
          <button className="btn primary" onClick={() => setUploading(true)}>Upload .pt checkpoint</button>
        </div>}
      </div>
      {(data || []).length === 0 && <Empty>No models yet. Upload a checkpoint, or scan the configured models directory.</Empty>}
      {(data || []).map((m: any) => (
        <Card key={m.id} title={<>{m.name} <span className="muted small">{m.versions.length} version(s)</span></>} className="" actions={canEdit && <><button className="btn sm" onClick={() => setUploading(m.name as any)}>+ New version</button><button className="btn sm danger" onClick={() => setDelM(m)}>Delete model</button></>}>
          <div className="tbl-wrap"><table>
            <thead><tr><th>Version</th><th>Status</th><th>Load</th><th>Stage</th><th className="num">Params</th><th className="num">Size</th><th>SHA-256</th><th>Uploaded</th><th>Enabled</th><th /></tr></thead>
            <tbody>
              {m.versions.map((v: any) => (
                <tr key={v.id}>
                  <td><b>{v.version}</b> <span className="muted small">{v.architecture || ''}</span></td>
                  <td><Badge status={v.status} />{canAdmin && v.status === 'pending' && <button className="btn sm primary" style={{ marginLeft: 6 }} onClick={() => act(() => patch(`/model-versions/${v.id}`, { status: 'approved' }), 'Approved')}>Approve</button>}</td>
                  <td><Badge status={v.load_status} />{v.load_error && <div className="small" style={{ color: 'var(--err)' }}>{v.load_error.slice(0, 60)}</div>}</td>
                  <td>{v.stage ? <Badge status={v.stage} /> : <span className="na">—</span>}</td>
                  <td className="num">{v.num_params ? (v.num_params / 1e6).toFixed(2) + ' M' : '—'}</td>
                  <td className="num">{(v.size_bytes / 1e6).toFixed(1)} MB</td>
                  <td className="mono" title={v.sha256}>{v.sha256.slice(0, 12)}…</td>
                  <td>{when(v.created_at)}</td>
                  <td><input type="checkbox" disabled={!canEdit} checked={v.enabled} aria-label="enabled" onChange={(e) => act(() => patch(`/model-versions/${v.id}`, { enabled: e.target.checked }), 'Updated')} /></td>
                  <td className="row"><button className="btn sm" onClick={() => setDetail(v)}>Details</button>{canEdit && <button className="btn sm danger" onClick={() => setDelV({ ...v, mname: m.name })}>Delete</button>}</td>
                </tr>
              ))}
            </tbody>
          </table></div>
        </Card>
      ))}
      {delV && <Confirm danger text={`Delete ${delV.mname} ${delV.version}? You can then upload the correct checkpoint. (Not possible if runs used it - disable or deprecate instead.)`} onNo={() => setDelV(null)}
        onYes={() => { act(() => del(`/model-versions/${delV.id}`), 'Version deleted'); setDelV(null) }} />}
      {delM && <Confirm danger text={`Delete model "${delM.name}" and all ${delM.versions.length} version(s)? This cannot be undone.`} onNo={() => setDelM(null)}
        onYes={() => { act(() => del(`/models/${delM.id}`), 'Model deleted'); setDelM(null) }} />}
      {uploading && <UploadModal projectId={projectId} existing={typeof uploading === 'string' ? uploading : ''} models={data || []} onClose={() => setUploading(false)} onDone={() => { setUploading(false); reload() }} />}
      {detail && <VersionDetail v={detail} canAdmin={canAdmin} canEdit={canEdit} onClose={() => { setDetail(null); reload() }} act={act} />}
    </>
  )
}

function UploadModal({ projectId, existing, models, onClose, onDone }: any) {
  const { toast } = useApp()
  const [name, setName] = useState(existing || '')
  const [version, setVersion] = useState('v1')
  const [arch, setArch] = useState('')
  const [imgsz, setImgsz] = useState('640')
  const [rev, setRev] = useState('')
  const [train, setTrain] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [pct, setPct] = useState(0)
  const [busy, setBusy] = useState(false)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) return
    setBusy(true)
    try {
      let m = models.find((x: any) => x.name === name)
      if (!m) m = await post(`/projects/${projectId}/models`, { name })
      const f = new FormData()
      f.append('file', file); f.append('version', version); f.append('architecture', arch); f.append('imgsz', imgsz)
      if (rev) f.append('source_revision', rev)
      if (train) f.append('training_dataset', train)
      await upload(`/models/${m.id}/versions`, f, setPct)
      toast('Checkpoint registered; loading check running…')
      onDone()
    } catch (err) { toast(errMsg(err), 'err') } finally { setBusy(false) }
  }
  return (
    <Modal title="Register model version" onClose={onClose}>
      <form className="form" onSubmit={submit}>
        <div className="form cols">
          <label>Model name<input required list="mnames" value={name} onChange={(e) => setName(e.target.value)} placeholder="yolo26n" /><datalist id="mnames">{models.map((m: any) => <option key={m.id} value={m.name} />)}</datalist></label>
          <label>Version<input required value={version} onChange={(e) => setVersion(e.target.value)} /></label>
          <label>Architecture<input value={arch} onChange={(e) => setArch(e.target.value)} placeholder="YOLO26n" /></label>
          <label>Input image size<input type="number" value={imgsz} onChange={(e) => setImgsz(e.target.value)} /></label>
          <label>Source code revision<input value={rev} onChange={(e) => setRev(e.target.value)} placeholder="git sha" /></label>
          <label>Training dataset reference<input value={train} onChange={(e) => setTrain(e.target.value)} /></label>
        </div>
        <label>Checkpoint (.pt)<input type="file" accept=".pt" required onChange={(e) => setFile(e.target.files?.[0] || null)} /></label>
        <div className="muted small">Checkpoints are scanned statically for dangerous pickle imports, checksummed and stored immutably. Existing versions can never be overwritten.</div>
        {busy && <Progress value={pct} label={`${pct}%`} />}
        <div className="row end"><button type="button" className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={busy || !file}>Upload &amp; register</button></div>
      </form>
    </Modal>
  )
}

function VersionDetail({ v, onClose, act, canAdmin, canEdit }: any) {
  const { toast } = useApp()
  const runs = usePoll(() => get(`/model-versions/${v.id}/runs`), [v.id])
  const gates = usePoll(() => get(`/model-versions/${v.id}/gates`), [v.id])
  const fresh = usePoll(() => get(`/model-versions/${v.id}`), [v.id], 3000)
  const cur = fresh.data || v
  return (
    <Modal title={`${cur.name} ${cur.version}`} onClose={onClose} wide>
      <div className="grid g2">
        <div>
          <div className="kv">
            <div>Status</div><div><Badge status={cur.status} /> {cur.stage && <Badge status={cur.stage} />}</div>
            <div>Framework</div><div>{cur.framework} {cur.architecture}</div>
            <div>Classes</div><div className="pill-list">{Object.entries(cur.classes || {}).slice(0, 12).map(([k, n]: any) => <span key={k} className="tag">{k}: {n}</span>)}{Object.keys(cur.classes || {}).length > 12 && <span className="muted">+{Object.keys(cur.classes).length - 12}</span>}</div>
            <div>Parameters</div><div>{cur.num_params ?? '—'}</div>
            <div>Input size</div><div>{cur.imgsz ?? '—'}</div>
            <div>SHA-256</div><div className="mono">{cur.sha256}</div>
            <div>Source revision</div><div>{cur.source_revision || '—'}</div>
            <div>Training dataset</div><div>{cur.training_dataset || '—'}</div>
            <div>Source</div><div>{cur.source}</div>
            <div>Pickle scan</div><div>{cur.scan?.unknown?.length ? <span className="badge warn">{cur.scan.unknown.length} unknown imports</span> : <span className="badge ok">clean</span>} <span className="muted small">{cur.scan?.globals?.length} imports checked</span></div>
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            {canAdmin && ['approved', 'rejected', 'deprecated'].map((s) => <button key={s} className="btn sm" disabled={cur.status === s} onClick={() => act(() => patch(`/model-versions/${v.id}`, { status: s }), `Marked ${s}`)}>{s[0].toUpperCase() + s.slice(1)}</button>)}
            {canAdmin && <button className="btn sm primary" onClick={() => act(() => post(`/model-versions/${v.id}/promote`, { note: prompt('Promotion note') || '' }), 'Promoted to production')}>Promote…</button>}
            {canEdit && <button className="btn sm" onClick={async () => { try { const r = await get(`/model-versions/${v.id}/download-url`); downloadUrl(r.url) } catch (e) { toast(errMsg(e), 'err') } }}>Download</button>}
            {canEdit && <button className="btn sm" onClick={() => act(() => post(`/model-versions/${v.id}/reinspect`), 'Re-inspecting')}>Re-inspect</button>}
          </div>
        </div>
        <div>
          <h3>Quality gates {gates.data && <Badge status={gates.data.passed ? 'completed' : 'failed'} />}</h3>
          <table><tbody>{(gates.data?.checks || []).map((c: any) => (
            <tr key={c.name}><td>{c.passed ? '✅' : '❌'} {c.name}</td><td className="num">{fmt(c.actual)}</td><td className="muted small">{c.note || `required ${c.required}`}</td></tr>))}</tbody></table>
          <div className="muted small">Promotion is a separate, audited action and requires an approved version with all gates passing.</div>
        </div>
      </div>
      <h3 style={{ marginTop: 14 }}>Run history</h3>
      <div className="tbl-wrap"><table><thead><tr><th>Run</th><th>Dataset</th><th>Status</th><th className="num">mAP50–95</th><th className="num">Recall</th><th>Finished</th></tr></thead>
        <tbody>{(runs.data || []).map((r: any) => <tr key={r.id}><td><Link to={`/runs/${r.id}`} onClick={onClose}>#{r.experiment_number}</Link></td><td>{r.dataset_name} {r.dataset_version}</td><td><Badge status={r.status} /></td><td className="num">{fmt(r.summary?.map50_95)}</td><td className="num">{fmt(r.summary?.recall_fixed)}</td><td>{when(r.finished_at)}</td></tr>)}</tbody></table></div>
    </Modal>
  )
}
