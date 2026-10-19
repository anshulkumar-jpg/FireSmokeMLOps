import { useState } from 'react'
import { useApp } from '../app'
import { del, errMsg, get, put, when } from '../api'
import { Badge, Card, NoProject, usePoll } from '../components/ui'

const ROLES = [['viewer', 'Viewer — read results, download reports'], ['ml_engineer', 'ML Engineer — upload, run, compare'], ['admin', 'Admin — manage resources & configuration'], ['owner', 'Owner — members, deletion']]

export default function Team() {
  const { projectId, toast, canAdmin, user, project } = useApp()
  const members = usePoll(() => (projectId ? get(`/projects/${projectId}/members`) : Promise.resolve([])), [projectId])
  const audit = usePoll(() => (projectId && canAdmin ? get(`/projects/${projectId}/audit?limit=100`) : Promise.resolve([])), [projectId, canAdmin], 10000)
  const [email, setEmail] = useState('')
  const [role, setRole] = useState('viewer')
  if (!projectId) return <NoProject />
  const save = async (em: string, r: string) => { try { await put(`/projects/${projectId}/members`, { email: em, role: r }); toast('Member saved'); members.reload(); setEmail('') } catch (e) { toast(errMsg(e), 'err') } }
  return (
    <>
      <div className="page-h"><div><h1>Team &amp; Access</h1><div className="muted">Project roles are enforced by the API on every request</div></div></div>
      <div className="grid g2">
        <Card title="Members">
          <table><thead><tr><th>User</th><th>Role</th><th /></tr></thead>
            <tbody>{(members.data || []).map((m: any) => (
              <tr key={m.id}><td>{m.email}{m.user_id === user.id && <span className="muted small"> (you)</span>}</td>
                <td>{canAdmin ? <select value={m.role} onChange={(e) => save(m.email, e.target.value)} aria-label={`role for ${m.email}`}>{ROLES.map(([r]) => <option key={r}>{r}</option>)}</select> : <Badge status={m.role} />}</td>
                <td>{canAdmin && <button className="btn sm danger" onClick={() => del(`/projects/${projectId}/members/${m.user_id}`).then(() => members.reload()).catch((e) => toast(errMsg(e), 'err'))}>Remove</button>}</td></tr>))}</tbody></table>
          {canAdmin && (
            <form className="row" style={{ marginTop: 12 }} onSubmit={(e) => { e.preventDefault(); save(email, role) }}>
              <input type="email" required placeholder="registered user's email" value={email} onChange={(e) => setEmail(e.target.value)} aria-label="member email" />
              <select value={role} onChange={(e) => setRole(e.target.value)} aria-label="new member role">{ROLES.map(([r]) => <option key={r}>{r}</option>)}</select>
              <button className="btn primary">Add / update</button>
            </form>)}
        </Card>
        <Card title="Roles">{ROLES.map(([r, d]) => <div key={r} className="row"><Badge status={r} /><span className="small">{d}</span></div>)}
          <div className="muted small" style={{ marginTop: 8 }}>Project IDs are identifiers, not credentials: non-members get a 404 for everything in a project.</div></Card>
      </div>
      {canAdmin && (
        <Card title="Audit log (uploads, runs, exports, membership, deletions)">
          <div className="tbl-wrap" style={{ maxHeight: 360, overflow: 'auto' }}><table><thead><tr><th>Time</th><th>User</th><th>Action</th><th>Target</th><th>Detail</th></tr></thead>
            <tbody>{(audit.data || []).map((a: any) => <tr key={a.id}><td>{when(a.ts)}</td><td>{a.user_email || 'system'}</td><td><b>{a.action}</b></td><td className="mono">{(a.target || '').slice(0, 8)}</td><td className="mono">{JSON.stringify(a.detail).slice(0, 80)}</td></tr>)}</tbody></table></div>
        </Card>)}
    </>
  )
}
