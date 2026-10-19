import { Link } from 'react-router-dom'
import { useApp } from '../app'
import { fmt, get, post, when } from '../api'
import { Badge, Card, Chart, Empty, NoProject, PALETTE, Stat, usePoll } from '../components/ui'

export default function Overview() {
  const { projectId } = useApp()
  const { data: ov, error } = usePoll(() => (projectId ? get(`/projects/${projectId}/overview`) : Promise.resolve(null)), [projectId], 5000)
  const { data: hm } = usePoll(() => (projectId ? get(`/projects/${projectId}/analytics/heatmap?metric=map50_95`) : Promise.resolve(null)), [projectId], 15000)
  const { data: prf } = usePoll(async () => {
    if (!projectId) return null
    const d = await get(`/projects/${projectId}/comparisons/default?mode=latest&n=3`)
    if (!d.experiment_ids.length) return null
    return post_data(projectId, d.experiment_ids)
  }, [projectId], 15000)

  if (!projectId) return <NoProject />
  if (error) return <div className="alert error">{error}</div>
  if (!ov) return <div className="muted">Loading…</div>

  const trend = ov.trend
  const trendOpt = {
    tooltip: { trigger: 'axis' }, legend: { top: 0 }, grid: { left: 44, right: 16, top: 34, bottom: 30 },
    xAxis: { type: 'category', data: trend.points.map((p: any) => `#${p.number}`) },
    yAxis: { type: 'value', min: 0, max: 1 },
    series: [{ name: `${ov.ranking_metric} (macro over datasets)`, type: 'line', smooth: true, data: trend.points.map((p: any) => p.value), itemStyle: { color: PALETTE[0] } }],
  }
  const heatOpt = hm && hm.cells.length ? {
    tooltip: { formatter: (p: any) => `${hm.models[p.value[1]]?.label}<br/>${hm.datasets[p.value[0]]?.label}<br/><b>${fmt(p.value[2])}</b>` },
    grid: { left: 130, right: 20, top: 10, bottom: 70 },
    xAxis: { type: 'category', data: hm.datasets.map((d: any) => d.label), axisLabel: { rotate: 30, fontSize: 10 } },
    yAxis: { type: 'category', data: hm.models.map((m: any) => m.label) },
    visualMap: { min: 0, max: 1, calculable: false, orient: 'horizontal', left: 'center', bottom: 0, itemHeight: 90, inRange: { color: ['#fee2e2', '#fde68a', '#bbf7d0', '#16a34a'] } },
    series: [{ type: 'heatmap', label: { show: true, formatter: (p: any) => fmt(p.value[2], 2) },
      data: hm.cells.filter((c: any) => c.value !== null).map((c: any) => [hm.datasets.findIndex((d: any) => d.id === c.dataset_version_id), hm.models.findIndex((m: any) => m.id === c.model_version_id), c.value]) }],
  } : null
  const prfOpt = prf ? {
    tooltip: { trigger: 'axis' }, legend: { top: 0 }, grid: { left: 40, right: 10, top: 34, bottom: 28 },
    xAxis: { type: 'category', data: ['Precision', 'Recall', 'F1'] }, yAxis: { type: 'value', min: 0, max: 1 },
    series: prf.experiments.map((e: any, i: number) => ({ name: e.label, type: 'bar', itemStyle: { color: PALETTE[i % PALETTE.length] },
      data: ['precision_fixed', 'recall_fixed', 'f1_fixed'].map((k) => prf.aggregates[e.id]?.[k] ?? null) })),
  } : null

  return (
    <>
      <div className="page-h"><div><h1>Overview</h1><div className="muted">Project health and recent runs</div></div></div>
      <div className="grid g4" style={{ marginBottom: 14 }}>
        <Stat label="Registered models" value={ov.models} sub={`${ov.models_enabled} enabled`} />
        <Stat label="Completed runs" value={ov.completed_runs} sub={`${ov.running_runs} active · ${ov.failed_runs} failed`} />
        <Stat label={`Best model (${ov.ranking_metric})`} value={ov.best ? fmt(ov.best.score) : '—'} sub={ov.best ? `${ov.best.label} · ${ov.best.datasets} datasets` : 'no completed experiments'} />
        <Stat label="Dataset coverage" value={`${ov.dataset_coverage.tested}/${ov.dataset_coverage.available}`} sub="datasets tested / available" />
      </div>
      {ov.regressions.length > 0 && ov.regressions.map((r: any) => <div key={r.id} className="alert error"><b>Regression:</b> {r.message}</div>)}
      <div className="grid g2" style={{ marginBottom: 14 }}>
        <Card title={`${ov.ranking_metric} trend over time`}>{trend.points.length ? <Chart option={trendOpt} height={260} /> : <Empty>No completed experiments yet.</Empty>}</Card>
        <Card title="Precision / recall / F1 — latest 3 runs (fixed operating point)">{prfOpt ? <Chart option={prfOpt} height={260} /> : <Empty>No data yet.</Empty>}</Card>
      </div>
      <div className="grid g2" style={{ marginBottom: 14 }}>
        <Card title="Dataset-wise performance heatmap (mAP50–95)">{heatOpt ? <Chart option={heatOpt} height={Math.max(220, 60 + hm.models.length * 50)} /> : <Empty>No completed runs.</Empty>}</Card>
        <Card title="Warnings and failed jobs">
          {ov.warnings.length === 0 && ov.failed.length === 0 && <div className="muted">No validation warnings or failed jobs.</div>}
          {ov.warnings.map((w: any, i: number) => <div key={i} className={`alert ${w.kind === 'dataset_invalid' ? 'error' : 'warning'}`}>{w.message}</div>)}
          {ov.failed.map((r: any) => <div key={r.id} className="alert error"><Link to={`/runs/${r.id}`}>{r.model_name} {r.model_version} × {r.dataset_name}</Link>: {r.error?.message}</div>)}
        </Card>
      </div>
      <Card title="Recent test runs">
        <div className="tbl-wrap"><table>
          <thead><tr><th>Run</th><th>Model</th><th>Dataset</th><th>Status</th><th>Started</th><th className="num">mAP50–95</th></tr></thead>
          <tbody>
            {ov.recent_runs.map((r: any) => (
              <tr key={r.id}><td><Link to={`/runs/${r.id}`}>#{r.experiment_number}</Link></td><td>{r.model_name} {r.model_version}</td><td>{r.dataset_name} {r.dataset_version}</td>
                <td><Badge status={r.status} /></td><td>{when(r.started_at || r.created_at)}</td><td className="num">{fmt(r.summary?.map50_95)}</td></tr>
            ))}
            {ov.recent_runs.length === 0 && <tr><td colSpan={6} className="muted">No runs yet — launch one from Test Runs.</td></tr>}
          </tbody>
        </table></div>
      </Card>
    </>
  )
}

function post_data(projectId: string, ids: string[]) {
  return post(`/projects/${projectId}/comparisons/data`, { experiment_ids: ids })
}
