import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { useApp } from '../app'
import { errMsg, fmt, get, pct, post, when } from '../api'
import { Badge, Card, Chart, Empty, Progress, Tabs, usePoll, downloadUrl } from '../components/ui'

const ACTIVE = ['queued', 'validating', 'running_inference', 'calculating_metrics']

export default function RunDetail() {
  const { runId } = useParams()
  const { toast, canEdit, projectId } = useApp()
  const run = usePoll(() => get(`/runs/${runId}`), [runId], 2000)
  const r = run.data
  const done = r && !ACTIVE.includes(r.status)
  const metrics = usePoll(() => (r?.status === 'completed' ? get(`/runs/${runId}/metrics`) : Promise.resolve([])), [runId, r?.status])
  const events = usePoll(() => get(`/runs/${runId}/events`), [runId], done ? 0 : 2000)
  const log = usePoll(() => get(`/runs/${runId}/log`), [runId, r?.status], done ? 0 : 3000)
  const arts = usePoll(() => (done ? get(`/runs/${runId}/artifacts`) : Promise.resolve([])), [runId, r?.status])
  const cm = usePoll(() => (r?.status === 'completed' ? get(`/runs/${runId}/confusion-matrix`).catch(() => null) : Promise.resolve(null)), [runId, r?.status])
  const [tab, setTab] = useState('summary')
  if (run.error) return <div className="alert error">{run.error}</div>
  if (!r) return <div className="muted">Loading…</div>

  const m = metrics.data || []
  const g = (k: string, agg?: string) => m.find((x: any) => x.metric_key === k && x.class_id === null && (!agg || x.aggregation === agg))?.value
  const perClass: Record<string, any> = {}
  m.filter((x: any) => x.aggregation === 'class').forEach((x: any) => { (perClass[x.class_name] ||= {})[x.metric_key] = x.value })
  const act = async (p: string, ok: string) => { try { await post(p); toast(ok); run.reload() } catch (e) { toast(errMsg(e), 'err') } }
  const exportReport = async (format: string) => {
    try { const rep = await post('/reports', { project_id: r.project_id, kind: 'run', ids: [r.id], format }); downloadUrl(rep.url) } catch (e) { toast(errMsg(e), 'err') }
  }
  const cmOpt = cm.data ? {
    tooltip: { formatter: (p: any) => `GT <b>${cm.data.labels[p.value[1]]}</b> → predicted <b>${cm.data.labels[p.value[0]]}</b>: ${p.value[2]}` },
    grid: { left: 90, right: 20, top: 10, bottom: 90 },
    xAxis: { type: 'category', name: 'Predicted', nameLocation: 'middle', nameGap: 70, data: cm.data.labels, axisLabel: { rotate: 40, fontSize: 10 } },
    yAxis: { type: 'category', name: 'Ground truth', data: cm.data.labels, inverse: true, axisLabel: { fontSize: 10 } },
    visualMap: { min: 0, max: Math.max(1, ...cm.data.matrix.flat()), show: false, inRange: { color: ['#f8fafc', '#2563eb'] } },
    series: [{ type: 'heatmap', data: cm.data.matrix.flatMap((row: number[], i: number) => row.map((v: number, j: number) => [j, i, v])).filter((d: any) => d[2] > 0), label: { show: cm.data.labels.length <= 25 } }],
  } : null
  const active = ACTIVE.includes(r.status)
  const pr = r.progress || {}
  return (
    <>
      <div className="page-h">
        <div>
          <div className="muted small"><Link to="/runs">Test Runs</Link> / Run #{r.experiment_number}</div>
          <h1>{r.model_name} {r.model_version} <span className="muted">on</span> {r.dataset_name} {r.dataset_version} <Badge status={r.cancel_requested && active ? 'cancelling' : r.status} /></h1>
          <div className="muted small mono">{r.id} · protocol {r.protocol_key} · config {r.config_hash}</div>
        </div>
        <div className="row">
          {canEdit && active && <button className="btn danger" onClick={() => act(`/runs/${r.id}/cancel`, 'Cancellation requested')}>Cancel</button>}
          {canEdit && ['failed', 'cancelled'].includes(r.status) && <button className="btn primary" onClick={() => act(`/runs/${r.id}/retry`, 'Retry queued')}>Retry</button>}
          {r.status === 'completed' && <><button className="btn" onClick={() => exportReport('pdf')}>PDF</button><button className="btn" onClick={() => exportReport('csv')}>CSV</button><button className="btn" onClick={() => exportReport('json')}>JSON</button></>}
        </div>
      </div>
      {active && <Card><div className="row"><b>{pr.phase?.replace(/_/g, ' ')}</b><div style={{ width: 320 }}><Progress value={pr.total ? (pr.done / pr.total) * 100 : 3} label={`${pr.done || 0}/${pr.total || 0} images`} /></div><span className="muted small">attempt {r.current_attempt || 0} · retries {r.retry_count} · started {when(r.started_at)}</span></div></Card>}
      {r.status === 'failed' && <div className="alert error"><b>{r.error?.kind}</b>: {r.error?.message}</div>}
      {r.status === 'cancelled' && <div className="alert warning">Cancelled: {r.terminal_reason}</div>}
      <Tabs value={tab} onChange={setTab} tabs={[{ key: 'summary', label: 'Summary' }, { key: 'classes', label: 'Per-class' }, { key: 'confusion', label: 'Confusion matrix' }, { key: 'plots', label: 'Curves & plots' }, { key: 'log', label: 'Events & log' }, { key: 'config', label: 'Config & provenance' }, { key: 'artifacts', label: 'Artifacts' }]} />
      {tab === 'summary' && (r.status !== 'completed' ? <Empty>Metrics appear when the run completes.</Empty> : (
        <div className="stack">
          <div className="grid g4">
            {[['mAP50', g('map50', 'macro')], ['mAP50–95', g('map50_95')], ['Precision @ best-F1', g('precision', 'macro')], ['Recall @ best-F1', g('recall', 'macro')]].map(([k, v]: any) => <div key={k} className="card"><div className="muted small">{k}</div><div className="stat-v">{fmt(v)}</div></div>)}
          </div>
          <Card title={`Fixed operating point (confidence > ${r.config.operating_confidence}) — kept separate from best-F1`}>
            <div className="grid g4">
              {[['Precision', g('precision_fixed', 'macro')], ['Recall', g('recall_fixed', 'macro')], ['F1', g('f1_fixed', 'macro')], ['Best-F1 threshold', r.provenance?.best_f1_confidence]].map(([k, v]: any) => <div key={k}><div className="muted small">{k}</div><b style={{ fontSize: 18 }}>{fmt(v)}</b></div>)}
            </div>
          </Card>
          <div className="grid g2">
            <Card title="Detections (confusion matrix, fixed operating point)">
              <div className="kv">
                <div>Correctly detected (TP)</div><div>{g('cm_true_positives')}</div>
                <div>Missed objects (FN → background)</div><div>{g('cm_missed_objects')}</div>
                <div>Class confusions (e.g. fire as smoke)</div><div>{g('cm_class_confusions')}</div>
                <div>Background predicted as object (FP)</div><div>{g('cm_background_false_positives')}</div>
                <div>Total FP / FN</div><div>{g('cm_false_positives')} / {g('cm_false_negatives')}</div>
              </div>
            </Card>
            <Card title="Image-level (defined separately from detection metrics)">
              <div className="kv">
                <div>TP / TN / FP / FN images</div><div>{g('image_tp')} / {g('image_tn')} / {g('image_fp')} / {g('image_fn')}</div>
                <div>Accuracy</div><div>{pct(g('image_accuracy'))}</div>
                <div>Precision / recall</div><div>{pct(g('image_precision'))} / {pct(g('image_recall'))}</div>
                <div>False-positive rate on negatives</div><div>{pct(g('image_false_positive_rate'))}</div>
              </div>
            </Card>
            <Card title="Runtime and resources">
              <div className="kv">
                <div>Inference latency</div><div>{fmt(g('latency_inference_ms'), 2)} ms/img</div>
                <div>Total latency (pre+inf+post)</div><div>{fmt(g('latency_total_ms'), 2)} ms/img</div>
                <div>Throughput</div><div>{fmt(g('throughput_ips'), 1)} img/s</div>
                <div>Peak GPU / RAM</div><div>{fmt(g('peak_gpu_mb'), 0)} / {fmt(g('peak_ram_mb'), 0)} MB</div>
                <div>Parameters</div><div>{g('num_params')?.toLocaleString?.() ?? '—'}</div>
                <div>Device / batch</div><div>{r.provenance?.device} / {r.provenance?.batch_size}</div>
                <div>Evaluation duration</div><div>{fmt(g('eval_duration_s'), 1)} s</div>
              </div>
            </Card>
            <Card title="Dataset">
              <div className="kv"><div>Images / instances</div><div>{r.dataset_images} / {r.dataset_instances}</div><div>Dataset SHA-256</div><div className="mono">{r.dataset_sha256}</div><div>Model SHA-256</div><div className="mono">{r.model_sha256}</div></div>
            </Card>
          </div>
        </div>
      ))}
      {tab === 'classes' && (
        <Card><div className="tbl-wrap"><table><thead><tr><th>Class</th><th className="num">Instances</th><th className="num">AP50</th><th className="num">AP50–95</th><th className="num">Precision (fixed)</th><th className="num">Recall (fixed)</th><th className="num">F1 (fixed)</th><th className="num">Correct</th><th className="num">Missed</th><th className="num">Background FP</th></tr></thead>
          <tbody>{Object.entries(perClass).map(([c, v]: any) => <tr key={c}><td>{c}</td><td className="num">{fmt(v.instances, 0)}</td><td className="num">{fmt(v.ap50)}</td><td className="num">{fmt(v.ap50_95)}</td><td className="num">{fmt(v.precision_fixed)}</td><td className="num">{fmt(v.recall_fixed)}</td><td className="num">{fmt(v.f1_fixed)}</td><td className="num">{fmt(v.cm_correct, 0)}</td><td className="num">{fmt(v.cm_missed, 0)}</td><td className="num">{fmt(v.cm_background_fp, 0)}</td></tr>)}</tbody></table></div>
          <div className="muted small">Values shown as “—” are unavailable (e.g. precision for a class with no predictions), never zero.</div></Card>
      )}
      {tab === 'confusion' && (cm.data ? (
        <div className="grid g2">
          <Card title="Raw matrix (rows = ground truth, columns = prediction)"><Chart option={cmOpt} height={Math.max(300, cm.data.labels.length * 22 + 120)} />
            <div className="muted small">Matched at IoU ≥ {cm.data.iou_threshold}, confidence &gt; {cm.data.confidence_threshold}. {cm.data.matching_policy}.</div></Card>
          <Card title="Rendered image">{(arts.data || []).filter((a: any) => ['confusion_matrix', 'confusion_matrix_normalized'].includes(a.kind)).map((a: any) => <img key={a.kind} src={a.url} alt={a.kind} style={{ width: '100%', marginBottom: 8 }} />)}</Card>
        </div>) : <Empty>No confusion matrix available.</Empty>)}
      {tab === 'plots' && <div className="grid g2">{(arts.data || []).filter((a: any) => ['pr_curve', 'f1_curve', 'p_curve', 'r_curve', 'per_class_ap'].includes(a.kind)).map((a: any) => <Card key={a.kind} title={a.kind.replace(/_/g, ' ')}><img src={a.url} alt={a.kind} style={{ width: '100%' }} /></Card>)}{(arts.data || []).length === 0 && <Empty>Plots appear when the run completes.</Empty>}</div>}
      {tab === 'log' && (
        <div className="grid g2">
          <Card title="Lifecycle events"><div style={{ maxHeight: 400, overflow: 'auto' }}>{(events.data || []).map((e: any) => <div key={e.id} className="small"><span className="muted">{new Date(e.ts).toLocaleTimeString()}</span> <Badge status={e.level} /> {e.message}</div>)}</div></Card>
          <Card title="Job log"><pre className="log">{log.data?.log || '(empty)'}</pre></Card>
        </div>
      )}
      {tab === 'config' && (
        <div className="grid g2">
          <Card title="Resolved configuration snapshot (immutable)"><pre className="log">{JSON.stringify(r.config, null, 2)}</pre></Card>
          <Card title="Provenance"><pre className="log">{JSON.stringify(r.provenance || {}, null, 2)}</pre>
            <h3 style={{ marginTop: 10 }}>Attempts</h3>{(r.attempt_history || []).map((a: any) => <div key={a.id} className="small">#{a.attempt} <Badge status={a.status} /> {a.worker_id} {a.error}</div>)}</Card>
        </div>
      )}
      {tab === 'artifacts' && <Card><table><thead><tr><th>Artifact</th><th>Type</th><th className="num">Size</th><th>SHA-256</th><th /></tr></thead><tbody>{(arts.data || []).map((a: any) => <tr key={a.kind}><td>{a.kind}</td><td>{a.content_type}</td><td className="num">{(a.size_bytes / 1024).toFixed(1)} KB</td><td className="mono">{a.sha256.slice(0, 16)}…</td><td><a href={a.url} download>Download</a></td></tr>)}</tbody></table><div className="muted small">Links are signed and expire in a few minutes.</div></Card>}
    </>
  )
}
