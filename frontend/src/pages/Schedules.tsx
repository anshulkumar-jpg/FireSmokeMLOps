import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../app'
import { del, errMsg, get, post, put, when } from '../api'
import { Badge, Card, Empty, Modal, NoProject, usePoll } from '../components/ui'

export default function Schedules() {
  const { projectId, toast, canAdmin, canEdit, project, refreshProject } = useApp()
  const sch = usePoll(() => (projectId ? get(`/projects/${projectId}/schedules`) : Promise.resolve([])), [projectId], 5000)
  const alerts = usePoll(() => (projectId ? get(`/projects/${projectId}/alerts`) : Promise.resolve([])), [projectId], 8000)
  const [creating, setCreating] = useState(false)
  const [f, setF] = useState<any>({ name: 'nightly-regression', kind: 'nightly', interval_minutes: 60, at_time: '02:00', model_selection: 'approved', dataset_selection: 'all_test' })
  if (!projectId) return <NoProject />
  const create = async (e: React.FormEvent) => {
    e.preventDefault()
    try { await post(`/projects/${projectId}/schedules`, { ...f, interval_minutes: f.kind === 'interval' ? Number(f.interval_minutes) : null }); setCreating(false); sch.reload(); toast('Schedule created') } catch (err) { toast(errMsg(err), 'err') }
  }
  const toggleAuto = async () => {
    try { await post(`/projects/${projectId}/config`, { auto_evaluate_new_models: !project.config.auto_evaluate_new_models }); await refreshProject(); toast('Automation setting saved (new config version)') } catch (e) { toast(errMsg(e), 'err') }
  }
  return (
    <>
      <div className="page-h"><div><h1>Schedules</h1><div className="muted">Automated recurring evaluations — always pinned to model version, dataset version and config snapshot</div></div>
        {canAdmin && <button className="btn primary" onClick={() => setCreating(true)}>New schedule</button>}</div>
      <div className="grid g2">
        <Card title="Automation settings">
          <label className="check"><input type="checkbox" disabled={!canAdmin} checked={!!project?.config?.auto_evaluate_new_models} onChange={toggleAuto} />Evaluate every new model version automatically (on all compatible test datasets)</label>
          <div className="muted small" style={{ margin: '8px 0' }}>Schedules of kind “on_new_dataset” evaluate selected models whenever a valid dataset version is added. Nightly / interval schedules run regression tests. Promotion is never automatic — see Models → Promote.</div>
        </Card>
        <Card title="Alerts & regression notices">
          {(alerts.data || []).slice(0, 8).map((a: any) => <div key={a.id} className={`alert ${a.severity === 'critical' ? 'error' : 'warning'}`} style={{ opacity: a.resolved ? 0.5 : 1 }}><b>{a.kind.replace(/_/g, ' ')}</b> — {a.message}{a.run_id && <> · <Link to={`/runs/${a.run_id}`}>run</Link></>}</div>)}
          {(alerts.data || []).length === 0 && <div className="muted">No alerts. Configure thresholds in Settings.</div>}
        </Card>
      </div>
      <Card title="Schedules" className="">
        {(sch.data || []).length === 0 ? <Empty>No schedules yet.</Empty> : (
          <div className="tbl-wrap"><table><thead><tr><th>Name</th><th>Kind</th><th>When</th><th>Models</th><th>Datasets</th><th>Next run</th><th>Last run</th><th>Enabled</th><th /></tr></thead>
            <tbody>{sch.data.map((s: any) => (
              <tr key={s.id}><td>{s.name}</td><td><Badge status={s.kind} /></td><td>{s.kind === 'interval' ? `every ${s.interval_minutes} min` : s.kind === 'nightly' ? `${s.at_time || '02:00'} UTC` : 'on new dataset'}</td>
                <td>{Array.isArray(s.model_selection) ? `${s.model_selection.length} pinned` : s.model_selection}</td><td>{Array.isArray(s.dataset_selection) ? `${s.dataset_selection.length} pinned` : s.dataset_selection}</td>
                <td>{when(s.next_run_at)}</td><td>{when(s.last_run_at)}</td>
                <td><input type="checkbox" disabled={!canAdmin} checked={s.enabled} aria-label="enabled" onChange={async (e) => { try { await put(`/schedules/${s.id}`, { ...s, enabled: e.target.checked }); sch.reload() } catch (er) { toast(errMsg(er), 'err') } }} /></td>
                <td className="row">{canEdit && <button className="btn sm" onClick={() => post(`/schedules/${s.id}/run-now`).then(() => toast('Batch started')).catch((e) => toast(errMsg(e), 'err'))}>Run now</button>}
                  {canAdmin && <button className="btn sm danger" onClick={() => del(`/schedules/${s.id}`).then(sch.reload)}>Delete</button>}</td></tr>))}</tbody></table></div>)}
      </Card>
      {creating && (
        <Modal title="New schedule" onClose={() => setCreating(false)}>
          <form className="form" onSubmit={create}>
            <label>Name<input required value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></label>
            <label>Kind<select value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value })}><option value="nightly">Nightly regression test</option><option value="interval">Every N minutes</option><option value="on_new_dataset">When a new dataset version is added</option></select></label>
            {f.kind === 'nightly' && <label>Time of day (UTC)<input type="time" value={f.at_time} onChange={(e) => setF({ ...f, at_time: e.target.value })} /></label>}
            {f.kind === 'interval' && <label>Interval (minutes, ≥ 5)<input type="number" min={5} value={f.interval_minutes} onChange={(e) => setF({ ...f, interval_minutes: e.target.value })} /></label>}
            <label>Models<select value={f.model_selection} onChange={(e) => setF({ ...f, model_selection: e.target.value })}><option value="approved">Approved versions</option><option value="enabled">All enabled versions</option></select></label>
            <div className="row end"><button type="button" className="btn" onClick={() => setCreating(false)}>Cancel</button><button className="btn primary">Create</button></div>
          </form>
        </Modal>
      )}
    </>
  )
}
