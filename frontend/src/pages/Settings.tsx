import { useEffect, useState } from 'react'
import { useApp } from '../app'
import { errMsg, get, post } from '../api'
import { Card, NoProject, usePoll } from '../components/ui'

const num = (v: any) => (v === '' || v === null || v === undefined ? null : Number(v))

export default function Settings() {
  const { project, projectId, canAdmin, toast, refreshProject } = useApp()
  const info = usePoll(() => get('/system/info'), [])
  const queue = usePoll(() => get('/system/queue'), [], 4000)
  const [ev, setEv] = useState<any>({})
  const [al, setAl] = useState<any>({})
  const [gt, setGt] = useState<any>({})
  const [ret, setRet] = useState<any>('')
  useEffect(() => {
    if (!project) return
    const c = project.config
    setEv({ image_size: 640, operating_confidence: 0.25, confidence_threshold: 0.001, nms_iou_threshold: 0.7, device: 'auto', batch_size: 16, protocol_version: '1.0', ...c.evaluation })
    setAl({ ...c.alerts }); setGt({ ...c.quality_gates }); setRet(c.retention_days ?? '')
  }, [project?.config_version, project?.id])
  if (!projectId || !project) return <NoProject />
  const save = async () => {
    try {
      await post(`/projects/${projectId}/config`, {
        evaluation: { ...ev, image_size: Number(ev.image_size), operating_confidence: Number(ev.operating_confidence), confidence_threshold: Number(ev.confidence_threshold), nms_iou_threshold: Number(ev.nms_iou_threshold), batch_size: Number(ev.batch_size) },
        alerts: { min_map50_95: num(al.min_map50_95), min_recall: num(al.min_recall), max_latency_ms: num(al.max_latency_ms), max_negative_fp_images_ratio: num(al.max_negative_fp_images_ratio), regression_tolerance: num(al.regression_tolerance) ?? 0.02 },
        quality_gates: { min_map50_95: num(gt.min_map50_95), min_recall_per_class: num(gt.min_recall_per_class), max_latency_ms: num(gt.max_latency_ms), max_peak_gpu_mb: num(gt.max_peak_gpu_mb), require_no_failures: gt.require_no_failures !== false },
        retention_days: num(ret), note: 'settings saved in UI',
      })
      await refreshProject()
      toast('Saved as a new project config version — existing runs keep their original snapshot')
    } catch (e) { toast(errMsg(e), 'err') }
  }
  const f = (st: any, setSt: any, k: string, type = 'number', step?: string) => <input type={type} step={step} disabled={!canAdmin} value={st[k] ?? ''} onChange={(e) => setSt({ ...st, [k]: e.target.value })} />
  return (
    <>
      <div className="page-h"><div><h1>Settings</h1><div className="muted">Compute, storage, alerts, quality gates and evaluation defaults for {project.name}</div></div>
        {canAdmin && <button className="btn primary" onClick={save}>Save (new config version)</button>}</div>
      <div className="grid g2">
        <Card title="Compute & storage">
          <div className="kv">
            <div>GPU</div><div>{info.data?.gpu ? `${info.data.gpu.name} (${info.data.gpu.memory_mb} MB)` : 'none detected — CPU evaluation'}</div>
            <div>Storage free</div><div>{info.data?.storage_free_gb} GB (private local object store; signed, expiring URLs)</div>
            <div>Upload limits</div><div>model ≤ {info.data?.limits.max_model_mb} MB · ZIP ≤ {info.data?.limits.max_zip_mb} MB · ≤ {info.data?.limits.max_zip_files} files</div>
            <div>Job retries</div><div>up to {info.data?.max_attempts} attempts, exponential backoff, deterministic failures never retried</div>
            <div>Queue</div><div>{JSON.stringify(queue.data?.jobs || {})} · workers: {(queue.data?.active_workers || []).join(', ') || 'none active'}</div>
            <div>Database</div><div>MongoDB (local)</div>
          </div>
        </Card>
        <Card title="Evaluation protocol defaults (project level)">
          <div className="form cols">
            <label>Image size{f(ev, setEv, 'image_size')}</label>
            <label>Operating confidence{f(ev, setEv, 'operating_confidence', 'number', '0.01')}</label>
            <label>Collection confidence{f(ev, setEv, 'confidence_threshold', 'number', '0.001')}</label>
            <label>NMS IoU{f(ev, setEv, 'nms_iou_threshold', 'number', '0.05')}</label>
            <label>Batch size{f(ev, setEv, 'batch_size')}</label>
            <label>Protocol version{f(ev, setEv, 'protocol_version', 'text')}</label>
            <label>Device<select disabled={!canAdmin} value={ev.device} onChange={(e) => setEv({ ...ev, device: e.target.value })}><option value="auto">Automatic</option><option value="gpu">GPU</option><option value="cpu">CPU</option></select></label>
            <label>Retention (days, blank = forever){f({ r: ret }, (x: any) => setRet(x.r), 'r')}</label>
          </div>
          <div className="muted small">Precedence: project defaults → evaluation config → model overrides → explicit run overrides.</div>
        </Card>
        <Card title="Alert thresholds (blank = disabled)">
          <div className="form cols">
            <label>Min mAP50–95{f(al, setAl, 'min_map50_95', 'number', '0.01')}</label>
            <label>Min recall (every class){f(al, setAl, 'min_recall', 'number', '0.01')}</label>
            <label>Max latency (ms){f(al, setAl, 'max_latency_ms')}</label>
            <label>Max FP-image rate on negatives{f(al, setAl, 'max_negative_fp_images_ratio', 'number', '0.01')}</label>
            <label>Regression tolerance{f(al, setAl, 'regression_tolerance', 'number', '0.005')}</label>
          </div>
          <div className="muted small">For fire &amp; smoke, prioritise recall alongside false-positive control.</div>
        </Card>
        <Card title="Quality gates for promotion (blank = not required)">
          <div className="form cols">
            <label>Min mAP50–95 (macro){f(gt, setGt, 'min_map50_95', 'number', '0.01')}</label>
            <label>Min recall per class (worst dataset){f(gt, setGt, 'min_recall_per_class', 'number', '0.01')}</label>
            <label>Max latency (ms){f(gt, setGt, 'max_latency_ms')}</label>
            <label>Max peak GPU memory (MB){f(gt, setGt, 'max_peak_gpu_mb')}</label>
            <label className="check"><input type="checkbox" disabled={!canAdmin} checked={gt.require_no_failures !== false} onChange={(e) => setGt({ ...gt, require_no_failures: e.target.checked })} />No unresolved evaluation failures</label>
          </div>
        </Card>
      </div>
    </>
  )
}
