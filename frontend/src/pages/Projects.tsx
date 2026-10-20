import { useState } from 'react'
import { useApp } from '../app'
import { del, errMsg, patch, post, when } from '../api'
import { Badge, Card, Confirm, Empty, Modal, Tabs, usePoll } from '../components/ui'
import { get } from '../api'

export default function Projects() {
  const { projects, projectId, setProjectId, refreshProjects, refreshProject, project, toast, canAdmin } = useApp()
  const [creating, setCreating] = useState(false)
  const [name, setName] = useState('')
  const [task, setTask] = useState('detect')
  const [classes, setClasses] = useState('0: fire\n1: smoke')
  const [confirmDel, setConfirmDel] = useState(false)
  const [tab, setTab] = useState('config')
  const hist = usePoll(() => (projectId ? get(`/projects/${projectId}/config/history`) : Promise.resolve([])), [projectId, project?.config_version])

  const parseClasses = (t: string) => {
    const out: Record<string, string> = {}
    t.split('\n').map((l) => l.trim()).filter(Boolean).forEach((l, i) => {
      const m = l.match(/^(\d+)\s*[:=]\s*(.+)$/)
      if (m) out[m[1]] = m[2].trim()
      else out[String(i)] = l
    })
    return out
  }

  const create = async (e: React.FormEvent) => {
    e.preventDefault()
    try {
      const p = await post('/projects', { name, task, classes: classes.trim() ? parseClasses(classes) : undefined })
      await refreshProjects()
      setProjectId(p.id)
      setCreating(false)
      setName('')
      toast('Project created')
    } catch (err) { toast(errMsg(err), 'err') }
  }

  const rename = async () => {
    const n = prompt('New project name', project?.name)
    if (!n) return
    try { await patch(`/projects/${projectId}`, { name: n }); await refreshProjects(); await refreshProject() } catch (e) { toast(errMsg(e), 'err') }
  }
  const archive = async (a: boolean) => {
    try { await patch(`/projects/${projectId}`, { archived: a }); await refreshProjects(); toast(a ? 'Archived' : 'Restored') } catch (e) { toast(errMsg(e), 'err') }
  }
  const remove = async () => {
    try { await del(`/projects/${projectId}?confirm=${encodeURIComponent(project.name)}`); setConfirmDel(false); await refreshProjects(); toast('Project deleted') } catch (e) { toast(errMsg(e), 'err') }
  }
  const saveClasses = async () => {
    const t = prompt('Class mapping (one per line, "id: name")', Object.entries(project.config.classes || {}).map(([k, v]) => `${k}: ${v}`).join('\n'))
    if (t === null) return
    try { await post(`/projects/${projectId}/config`, { classes: parseClasses(t), note: 'class mapping edited in UI' }); await refreshProject(); toast('New config version created') } catch (e) { toast(errMsg(e), 'err') }
  }
  const setRank = async (m: string) => {
    try { await post(`/projects/${projectId}/config`, { ranking_metric: m }); await refreshProject(); toast('Ranking metric updated (new config version)') } catch (e) { toast(errMsg(e), 'err') }
  }

  return (
    <>
      <div className="page-h">
        <div><h1>Projects</h1><div className="muted">Every project is an independent workspace</div></div>
        <button className="btn primary" onClick={() => setCreating(true)}>New project</button>
      </div>
      <div className="grid g3" style={{ marginBottom: 14 }}>
        {projects.map((p) => (
          <div key={p.id} className="card" style={{ cursor: 'pointer', borderColor: p.id === projectId ? 'var(--brand)' : undefined }} onClick={() => setProjectId(p.id)}>
            <div className="row between"><h3>{p.name}</h3><Badge status={p.role} /></div>
            <div className="muted small">{p.description || '—'}</div>
            <div className="muted small">Created {when(p.created_at)} · config v{p.config_version}</div>
          </div>
        ))}
        {projects.length === 0 && <Empty>No projects yet. Create your first one.</Empty>}
      </div>
      {project && (
        <Card title={project.name} actions={<>
          {canAdmin && <button className="btn sm" onClick={rename}>Rename</button>}
          {canAdmin && <button className="btn sm" onClick={() => archive(!project.archived)}>{project.archived ? 'Restore' : 'Archive'}</button>}
          {project.role === 'owner' && <button className="btn sm danger" onClick={() => setConfirmDel(true)}>Delete</button>}
        </>}>
          <Tabs tabs={[{ key: 'config', label: 'Configuration' }, { key: 'history', label: 'Config history' }]} value={tab} onChange={setTab} />
          {tab === 'config' && (
            <div className="kv">
              <div>Task</div><div>{project.config.task}</div>
              <div>Config version</div><div>v{project.config_version} (versioned — old runs keep their original meaning)</div>
              <div>Class mapping</div>
              <div>
                {Object.keys(project.config.classes || {}).length ? <div className="pill-list">{Object.entries(project.config.classes).map(([k, v]: any) => <span key={k} className="tag">{k}: {v}</span>)}</div> : <span className="muted">Not set — adopted from the first registered model</span>}
                {canAdmin && <button className="btn sm" style={{ marginLeft: 8 }} onClick={saveClasses}>Edit</button>}
              </div>
              <div>Ranking metric</div>
              <div><select disabled={!canAdmin} value={project.config.ranking_metric} onChange={(e) => setRank(e.target.value)}>
                {['map50_95', 'map50', 'precision', 'recall', 'f1'].map((m) => <option key={m}>{m}</option>)}</select></div>
              <div>Default protocol</div>
              <div>{Object.keys(project.config.evaluation || {}).length === 0
                ? <span className="muted">Built-in defaults (image size 640, operating confidence 0.25, NMS IoU 0.7) � change in Settings</span>
                : <span className="mono">{Object.entries(project.config.evaluation).map(([k, v]) => `${k}=${v}`).join(' � ')}</span>}</div>
              <div>Auto-evaluate new models</div><div>{project.config.auto_evaluate_new_models ? 'enabled' : 'disabled'}</div>
              <div>Retention</div><div>{project.config.retention_days ? `${project.config.retention_days} days` : 'keep forever'}</div>
            </div>
          )}
          {tab === 'history' && (
            <table><thead><tr><th>Version</th><th>Created</th><th>Classes</th><th>Ranking</th><th>Note</th></tr></thead>
              <tbody>{(hist.data || []).map((h: any) => (
                <tr key={h.id}><td>v{h.version}</td><td>{when(h.created_at)}</td><td className="mono">{Object.values(h.classes || {}).slice(0, 8).join(', ') || '—'}</td><td>{h.ranking_metric}</td><td>{h.note || ''}</td></tr>))}</tbody></table>
          )}
        </Card>
      )}
      {creating && (
        <Modal title="New project" onClose={() => setCreating(false)}>
          <form className="form" onSubmit={create}>
            <label>Name<input required value={name} onChange={(e) => setName(e.target.value)} placeholder="FireSmokeDetection" autoFocus /></label>
            <label>Model task<select value={task} onChange={(e) => setTask(e.target.value)}>
              <option value="detect">Object detection</option><option value="classify">Classification</option><option value="segment">Segmentation</option><option value="other">Other</option></select></label>
            <label>Class names and IDs (optional — leave empty to adopt from the first model)<textarea value={classes} onChange={(e) => setClasses(e.target.value)} /></label>
            <div className="row end"><button type="button" className="btn" onClick={() => setCreating(false)}>Cancel</button><button className="btn primary">Create</button></div>
          </form>
        </Modal>
      )}
      {confirmDel && project && <Confirm danger confirmWord={project.name} text="This permanently deletes the project, its models, datasets, runs, metrics and files." onYes={remove} onNo={() => setConfirmDel(false)} />}
    </>
  )
}
