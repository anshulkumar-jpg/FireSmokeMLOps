import { useState } from 'react'
import { useApp } from '../app'
import { errMsg, get, post, when } from '../api'
import { Badge, Card, Empty, NoProject, usePoll, downloadUrl } from '../components/ui'

export default function Reports() {
  const { projectId, toast } = useApp()
  const reports = usePoll(() => (projectId ? get(`/projects/${projectId}/reports`) : Promise.resolve([])), [projectId])
  const exps = usePoll(() => (projectId ? get(`/projects/${projectId}/experiments?status=completed`) : Promise.resolve([])), [projectId])
  const [kind, setKind] = useState('experiment')
  const [ids, setIds] = useState<string[]>([])
  const [format, setFormat] = useState('pdf')
  const [busy, setBusy] = useState(false)
  if (!projectId) return <NoProject />
  const toggle = (id: string) => setIds((x) => (x.includes(id) ? x.filter((i) => i !== id) : [...x, id]))
  const gen = async () => {
    setBusy(true)
    try {
      const r = await post('/reports', { project_id: projectId, kind, ids, format })
      toast('Report generated from stored results')
      downloadUrl(r.url)
      reports.reload()
    } catch (e) { toast(errMsg(e), 'err') } finally { setBusy(false) }
  }
  const redownload = async (id: string) => { try { downloadUrl((await get(`/reports/${id}`)).url) } catch (e) { toast(errMsg(e), 'err') } }
  return (
    <>
      <div className="page-h"><div><h1>Reports</h1><div className="muted">Export PDF, CSV, and JSON — always generated from stored results, never by re-running inference</div></div></div>
      <div className="grid g2">
        <Card title="Generate report">
          <div className="form">
            <label>Report type<select value={kind} onChange={(e) => { setKind(e.target.value); setIds([]) }}><option value="experiment">Experiment (all datasets of a run)</option><option value="comparison">Comparison of experiments</option></select></label>
            <label>Format<select value={format} onChange={(e) => setFormat(e.target.value)}><option value="pdf">PDF (human-readable, with plots)</option><option value="csv">CSV (spreadsheets)</option><option value="json">JSON (CI pipelines)</option></select></label>
            <div style={{ maxHeight: 240, overflow: 'auto' }}>{(exps.data || []).map((e: any) => <label key={e.id} className="check"><input type={kind === 'experiment' ? 'radio' : 'checkbox'} checked={ids.includes(e.id)} onChange={() => (kind === 'experiment' ? setIds([e.id]) : toggle(e.id))} />Run {e.number} · {e.model_name} {e.model_version} <span className="muted small">{e.counts?.total} datasets</span></label>)}
              {(exps.data || []).length === 0 && <Empty>No completed experiments.</Empty>}</div>
            <button className="btn primary" disabled={!ids.length || busy} onClick={gen}>{busy ? 'Generating…' : 'Generate & download'}</button>
          </div>
        </Card>
        <Card title="Previous exports">
          <div className="tbl-wrap"><table><thead><tr><th>Created</th><th>Type</th><th>Format</th><th>Protocol</th><th>SHA-256</th><th /></tr></thead>
            <tbody>{(reports.data || []).map((r: any) => <tr key={r.id}><td>{when(r.created_at)}</td><td>{r.kind}</td><td><Badge status={r.format} /></td><td className="mono">{(r.metric_protocols || []).join(', ')}</td><td className="mono">{r.sha256.slice(0, 10)}…</td><td><button className="btn sm" onClick={() => redownload(r.id)}>Download</button></td></tr>)}</tbody></table></div>
        </Card>
      </div>
    </>
  )
}
