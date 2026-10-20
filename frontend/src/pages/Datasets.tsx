import { useState } from 'react'
import { useApp } from '../app'
import { del, errMsg, get, patch, post, upload, when } from '../api'
import { Badge, Card, Confirm, Empty, Modal, NoProject, Progress, Tabs, usePoll } from '../components/ui'

const CHECKLIST = ['ZIP is readable and has no unsafe paths', 'YAML syntax and required fields are valid', 'Image files can be decoded',
  'Labels have valid class IDs and normalized coordinates', 'Image/label pairs and missing labels are reported', 'Duplicate-image analysis completed']

export default function Datasets() {
  const { projectId, toast, canEdit, canAdmin } = useApp()
  const [showArchived, setShowArchived] = useState(false)
  const { data, reload } = usePoll(() => (projectId ? get(`/projects/${projectId}/datasets?include_archived=${showArchived}`) : Promise.resolve([])), [projectId, showArchived], 3000)
  const [uploading, setUploading] = useState<any>(false)
  const [detail, setDetail] = useState<string | null>(null)
  const [delDs, setDelDs] = useState<any>(null)
  const [delVer, setDelVer] = useState<any>(null)
  if (!projectId) return <NoProject />
  return (
    <>
      <div className="page-h">
        <div><h1>Test Datasets</h1><div className="muted">Upload YOLO-format ZIPs; each is validated before it can be evaluated</div></div>
        <div className="row">
          <label className="check"><input type="checkbox" checked={showArchived} onChange={(e) => setShowArchived(e.target.checked)} />Show archived</label>
          {canEdit && <button className="btn primary" onClick={() => setUploading(true)}>Upload dataset ZIP</button>}
        </div>
      </div>
      {(data || []).length === 0 && <Empty>No datasets yet. Expected ZIP layout: <span className="mono">images/test/*.jpg, labels/test/*.txt, data.yaml</span></Empty>}
      <div className="stack">
        {(data || []).map((d: any) => (
          <Card key={d.id} title={<>{d.name} <span className="tag">{d.kind}</span> {d.archived && <Badge status="deprecated" />}</>} actions={canEdit && <><button className="btn sm" onClick={() => setUploading(d.name)}>+ New version</button><button className="btn sm danger" onClick={() => setDelDs(d)}>Delete dataset</button></>}>
            <div className="tbl-wrap"><table>
              <thead><tr><th>Version</th><th>Status</th><th className="num">Images</th><th className="num">Annotations</th><th className="num">Empty-label</th><th className="num">Missing labels</th><th className="num">Duplicates</th><th>SHA-256</th><th>Uploaded</th><th /></tr></thead>
              <tbody>{d.versions.map((v: any) => (
                <tr key={v.id}><td><b>{v.version}</b></td><td><Badge status={v.status} /></td><td className="num">{v.image_count}</td><td className="num">{v.annotation_count}</td>
                  <td className="num">{v.report?.empty_label_images ?? '—'}</td><td className="num">{v.report?.missing_label_files ?? '—'}</td><td className="num">{v.report?.duplicate_images ?? '—'}</td>
                  <td className="mono">{v.sha256.slice(0, 10)}…</td><td>{when(v.created_at)}</td><td className="row"><button className="btn sm" onClick={() => setDetail(v.id)}>Open</button>{canEdit && <button className="btn sm danger" onClick={() => setDelVer({ ...v, dname: d.name })}>Delete</button>}</td></tr>))}</tbody>
            </table></div>
          </Card>
        ))}
      </div>
      {delDs && <Confirm danger text={`Delete dataset "${delDs.name}" and all ${delDs.versions.length} version(s)? This cannot be undone. (Not possible if runs used it � archive instead.)`} onNo={() => setDelDs(null)}
        onYes={async () => { try { await del(`/datasets/${delDs.id}`); toast('Dataset deleted'); reload() } catch (e) { toast(errMsg(e), 'err') } setDelDs(null) }} />}
      {delVer && <Confirm danger text={`Delete ${delVer.dname} ${delVer.version}? You can then upload the correct ZIP as a new version.`} onNo={() => setDelVer(null)}
        onYes={async () => { try { await del(`/dataset-versions/${delVer.id}`); toast('Version deleted'); reload() } catch (e) { toast(errMsg(e), 'err') } setDelVer(null) }} />}
      {uploading && <UploadModal projectId={projectId} existing={typeof uploading === 'string' ? uploading : ''} datasets={data || []} onClose={() => setUploading(false)} onDone={() => { setUploading(false); reload() }} />}
      {detail && <Detail id={detail} onClose={() => { setDetail(null); reload() }} canAdmin={canAdmin} canEdit={canEdit} projectId={projectId} datasets={data || []} toast={toast} />}
    </>
  )
}

function UploadModal({ projectId, existing, datasets, onClose, onDone }: any) {
  const { toast } = useApp()
  const [name, setName] = useState(existing)
  const [kind, setKind] = useState('test')
  const [version, setVersion] = useState('')
  const [policy, setPolicy] = useState('error')
  const [file, setFile] = useState<File | null>(null)
  const [pct, setPct] = useState(0)
  const [busy, setBusy] = useState(false)
  const [over, setOver] = useState(false)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) return
    setBusy(true)
    try {
      let d = datasets.find((x: any) => x.name === name)
      if (!d) d = await post(`/projects/${projectId}/datasets`, { name, kind })
      const f = new FormData()
      f.append('file', file); f.append('missing_labels', policy)
      if (version) f.append('version', version)
      await upload(`/datasets/${d.id}/versions`, f, setPct)
      toast('Uploaded; validation running…')
      onDone()
    } catch (err) { toast(errMsg(err), 'err') } finally { setBusy(false) }
  }
  return (
    <Modal title="Upload test dataset" onClose={onClose}>
      <form className="form" onSubmit={submit}>
        <div className="form cols">
          <label>Dataset name<input required list="dnames" value={name} onChange={(e) => setName(e.target.value)} placeholder="cctv-daylight" /><datalist id="dnames">{datasets.map((d: any) => <option key={d.id} value={d.name} />)}</datalist></label>
          <label>Kind<select value={kind} onChange={(e) => setKind(e.target.value)} disabled={!!datasets.find((x: any) => x.name === name)}><option value="test">Test</option><option value="validation">Validation</option><option value="train">Training reference</option></select></label>
          <label>Version (blank = next)<input value={version} onChange={(e) => setVersion(e.target.value)} /></label>
          <label>Images without a label file<select value={policy} onChange={(e) => setPolicy(e.target.value)}><option value="error">Report as error (recommended)</option><option value="negative">Treat as background images</option></select></label>
        </div>
        <div className={`dz ${over ? 'over' : ''}`} onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); setFile(e.dataTransfer.files[0] || null) }}>
          {file ? <b>{file.name} · {(file.size / 1e6).toFixed(1)} MB</b> : 'Drop a .zip here or'} <input type="file" accept=".zip" onChange={(e) => setFile(e.target.files?.[0] || null)} />
        </div>
        <details><summary className="muted small">Validation checklist</summary><ul className="small muted">{CHECKLIST.map((c) => <li key={c}>{c}</li>)}</ul></details>
        {busy && <Progress value={pct} label={`${pct}%`} />}
        <div className="row end"><button type="button" className="btn" onClick={onClose}>Cancel</button><button className="btn primary" disabled={busy || !file}>{busy ? 'Uploading…' : 'Upload'}</button></div>
      </form>
    </Modal>
  )
}

function Detail({ id, onClose, canAdmin, canEdit, projectId, datasets, toast }: any) {
  const { data: v, reload } = usePoll(() => get(`/dataset-versions/${id}`), [id], 2500)
  const [tab, setTab] = useState('report')
  const [confirmDel, setConfirmDel] = useState(false)
  const [cls, setCls] = useState<number | ''>('')
  const [page, setPage] = useState(0)
  const preview = usePoll(() => (v?.status === 'valid' && tab === 'preview' ? get(`/dataset-versions/${id}/preview?limit=24&offset=${page * 24}${cls !== '' ? `&class_id=${cls}` : ''}`) : Promise.resolve(null)), [id, tab, page, cls, v?.status])
  const [other, setOther] = useState('')
  const [ov, setOv] = useState<any>(null)
  if (!v) return null
  const r = v.report || {}
  const allVersions = datasets.flatMap((d: any) => d.versions.map((x: any) => ({ ...x, dname: d.name }))).filter((x: any) => x.id !== id)
  const names = v.class_overrides || v.classes || {}
  const editClasses = async () => {
    const t = prompt('Edit class names (id: name per line)', Object.entries(names).map(([k, n]) => `${k}: ${n}`).join('\n'))
    if (t === null) return
    const out: any = {}
    t.split('\n').filter(Boolean).forEach((l) => { const m = l.match(/^(\d+)\s*:\s*(.+)$/); if (m) out[m[1]] = m[2].trim() })
    try { await patch(`/dataset-versions/${id}/classes`, { classes: out }); reload(); toast('Class mapping updated') } catch (e) { toast(errMsg(e), 'err') }
  }
  return (
    <Modal title={`${v.name} ${v.version}`} onClose={onClose} wide>
      <div className="row between"><div><Badge status={v.status} /> <span className="muted small">{v.image_count} images · {v.annotation_count} annotations · split "{v.split || '—'}" · missing-label policy: {v.missing_labels}</span></div>
        <div className="row">
          {canEdit && <button className="btn sm" onClick={() => post(`/dataset-versions/${id}/validate`).then(() => toast('Re-validating'))}>Re-validate</button>}
          {canAdmin && <button className="btn sm" onClick={() => patch(`/dataset-versions/${id}`, { archived: !v.archived }).then(reload)}>{v.archived ? 'Restore' : 'Archive'}</button>}
          {canEdit && <button className="btn sm danger" onClick={() => setConfirmDel(true)}>Delete</button>}
        </div></div>
      <div className="mono muted" style={{ margin: '6px 0' }}>sha256 {v.sha256}</div>
      <Tabs value={tab} onChange={setTab} tabs={[{ key: 'report', label: 'Validation report' }, { key: 'yaml', label: 'YAML & classes' }, { key: 'preview', label: 'Preview gallery' }, { key: 'overlap', label: 'Overlap check' }]} />
      {tab === 'report' && (
        <>
          {(r.errors || []).map((e: string, i: number) => <div key={i} className="alert error">{e}</div>)}
          {(r.warnings || []).map((e: string, i: number) => <div key={i} className="alert warning">{e}</div>)}
          {v.status === 'valid' && !(r.warnings || []).length && <div className="alert info">All checks passed.</div>}
          <div className="grid g4" style={{ margin: '10px 0' }}>
            {[['Images', r.image_count], ['Annotations', r.annotation_count], ['Empty-label (negatives)', r.empty_label_images], ['Missing label files', r.missing_label_files], ['Unreadable images', r.unreadable_images],
              ['Invalid label lines', r.invalid_label_lines], ['Unknown class IDs', r.unknown_class_ids], ['Duplicate images', r.duplicate_images]].map(([k, x]) => <div key={k as string} className="card"><div className="muted small">{k}</div><b style={{ fontSize: 20 }}>{x ?? '—'}</b></div>)}
          </div>
          <h3>Class counts</h3>
          <div className="pill-list">{Object.entries(r.class_counts || {}).map(([k, n]: any) => <span key={k} className="tag">{names[k] ?? k}: {n}</span>)}</div>
          {Object.entries(r.examples || {}).map(([k, list]: any) => (
            <details key={k} style={{ marginTop: 8 }}><summary>{k.replace(/_/g, ' ')} ({list.length}{list.length >= 20 ? '+' : ''} shown)</summary><pre className="log">{list.join('\n')}</pre></details>))}
        </>
      )}
      {tab === 'yaml' && (
        <div className="grid g2">
          <div><h3>data.yaml</h3><pre className="log">{v.yaml_text || '—'}</pre></div>
          <div><div className="row between"><h3>Class mapping {v.class_overrides && <span className="badge warn">overridden</span>}</h3>{canEdit && <button className="btn sm" onClick={editClasses}>Edit names</button>}</div>
            <table><tbody>{Object.entries(names).map(([k, n]: any) => <tr key={k}><td className="num">{k}</td><td>{n}</td><td className="num">{r.class_counts?.[k] ?? 0} boxes</td></tr>)}</tbody></table>
            <div className="muted small">Names can only be edited before any run has used this version; ids are fixed.</div></div>
        </div>
      )}
      {tab === 'preview' && (v.status !== 'valid' ? <Empty>Preview is available for valid datasets.</Empty> : (
        <>
          <div className="row"><label className="check">Filter by class <select value={cls} onChange={(e) => { setCls(e.target.value === '' ? '' : Number(e.target.value)); setPage(0) }}><option value="">All</option>{Object.entries(names).map(([k, n]: any) => <option key={k} value={k}>{n}</option>)}</select></label>
            <span className="muted small">{preview.data?.total ?? 0} images</span>
            <button className="btn sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button><button className="btn sm" disabled={!preview.data || (page + 1) * 24 >= preview.data.total} onClick={() => setPage(page + 1)}>Next</button></div>
          <div className="gallery" style={{ marginTop: 10 }}>{(preview.data?.items || []).map((it: any) => <figure key={it.name} style={{ margin: 0 }}><img loading="lazy" src={it.url} alt={it.name} /><figcaption className="small muted">{it.name} · {it.boxes} boxes</figcaption></figure>)}</div>
        </>))}
      {tab === 'overlap' && (
        <div className="stack">
          <div className="muted small">Exact-image (SHA-256) overlap with another dataset version, e.g. a training reference set, to detect data leakage.</div>
          <div className="row"><select value={other} onChange={(e) => setOther(e.target.value)}><option value="">Select dataset version…</option>{allVersions.map((x: any) => <option key={x.id} value={x.id}>{x.dname} {x.version}</option>)}</select>
            <button className="btn" disabled={!other} onClick={async () => { try { setOv(await get(`/dataset-versions/${id}/overlap?other=${other}`)) } catch (e) { toast(errMsg(e), 'err') } }}>Check</button></div>
          {ov && <div className={`alert ${ov.overlap ? 'warning' : 'info'}`}>{ov.overlap} of {ov.a_images} images also appear in the other dataset ({((ov.overlap_ratio_a || 0) * 100).toFixed(1)}%).{ov.examples.length > 0 && <pre className="log">{ov.examples.join('\n')}</pre>}</div>}
        </div>
      )}
      {confirmDel && <Confirm danger text="Delete this dataset version? This is only allowed if no runs reference it." onNo={() => setConfirmDel(false)} onYes={async () => { try { await del(`/dataset-versions/${id}`); onClose() } catch (e) { toast(errMsg(e), 'err'); setConfirmDel(false) } }} />}
    </Modal>
  )
}
