import { useState } from 'react'
import { useApp } from '../app'
import { fmt, get } from '../api'
import { Card, Chart, Empty, NoProject, PALETTE, Tabs, usePoll } from '../components/ui'

const METRICS = ['map50_95', 'map50', 'precision', 'recall', 'f1', 'precision_fixed', 'recall_fixed', 'f1_fixed', 'latency_total_ms', 'throughput_ips', 'image_accuracy']

export default function Analytics() {
  const { projectId } = useApp()
  const [tab, setTab] = useState('trends')
  const [metric, setMetric] = useState('map50_95')
  const trends = usePoll(() => (projectId && tab === 'trends' ? get(`/projects/${projectId}/analytics/trends?metric=${metric}`) : Promise.resolve(null)), [projectId, metric, tab])
  const heat = usePoll(() => (projectId && tab === 'heatmap' ? get(`/projects/${projectId}/analytics/heatmap?metric=${metric}`) : Promise.resolve(null)), [projectId, metric, tab])
  const trade = usePoll(() => (projectId && tab === 'tradeoff' ? get(`/projects/${projectId}/analytics/tradeoff?metric=${metric}`) : Promise.resolve(null)), [projectId, metric, tab])
  const dist = usePoll(() => (projectId && tab === 'distribution' ? get(`/projects/${projectId}/analytics/distribution?metric=${metric}`) : Promise.resolve(null)), [projectId, metric, tab])
  const errs = usePoll(async () => {
    if (!projectId || tab !== 'errors') return null
    const exps = await get(`/projects/${projectId}/experiments?status=completed&limit=6`)
    return get(`/projects/${projectId}/analytics/errors?experiment_ids=${exps.map((e: any) => e.id).join(',')}`)
  }, [projectId, tab])
  if (!projectId) return <NoProject />

  const trendOpt = trends.data && {
    tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 46, right: 14, top: 40, bottom: 30 },
    xAxis: { type: 'category', data: [...new Set([...trends.data.points.map((p: any) => p.number), ...Object.values(trends.data.per_dataset).flatMap((l: any) => l.map((x: any) => x.number))])].sort((a: any, b: any) => a - b).map((n) => `#${n}`) },
    yAxis: { type: 'value', min: 0 },
    series: [{ name: 'Macro mean', type: 'line', lineStyle: { width: 4 }, data: trends.data.points.map((p: any) => [`#${p.number}`, p.value]), itemStyle: { color: '#0f172a' } },
      ...Object.entries(trends.data.per_dataset).map(([name, l]: any, i) => ({ name, type: 'line', lineStyle: { width: 1.5 }, data: l.map((x: any) => [`#${x.number}`, x.value]), itemStyle: { color: PALETTE[i % PALETTE.length] } }))],
  }
  const heatOpt = heat.data && heat.data.cells.length ? {
    tooltip: { formatter: (p: any) => `${heat.data.models[p.value[1]].label}<br/>${heat.data.datasets[p.value[0]].label}<br/><b>${fmt(p.value[2])}</b>` },
    grid: { left: 150, right: 20, top: 10, bottom: 90 }, xAxis: { type: 'category', data: heat.data.datasets.map((d: any) => d.label), axisLabel: { rotate: 30, fontSize: 10 } },
    yAxis: { type: 'category', data: heat.data.models.map((m: any) => m.label), inverse: true },
    visualMap: { min: 0, max: Math.max(1, ...heat.data.cells.map((c: any) => c.value || 0)), orient: 'horizontal', left: 'center', bottom: 0, calculable: false, itemHeight: 90, inRange: { color: heat.data.lower_is_better ? ['#16a34a', '#fde68a', '#fee2e2'] : ['#fee2e2', '#fde68a', '#16a34a'] } },
    series: [{ type: 'heatmap', label: { show: true, formatter: (p: any) => fmt(p.value[2], 2) }, data: heat.data.cells.filter((c: any) => c.value !== null).map((c: any) => [heat.data.datasets.findIndex((d: any) => d.id === c.dataset_version_id), heat.data.models.findIndex((m: any) => m.id === c.model_version_id), c.value]) }],
  } : null
  const scatter = (xk: string, xn: string, yk: string, yn: string) => trade.data && ({
    tooltip: { formatter: (p: any) => `${p.data.name}<br/>${xn}: ${fmt(p.data.value[0], 2)}<br/>${yn}: ${fmt(p.data.value[1], 3)}` }, grid: { left: 56, right: 24, top: 20, bottom: 44 },
    xAxis: { type: 'value', name: xn, nameLocation: 'middle', nameGap: 28 }, yAxis: { type: 'value', name: yn },
    series: [{ type: 'scatter', symbolSize: 16, label: { show: true, position: 'right', formatter: (p: any) => p.data.name }, data: trade.data.points.map((p: any, i: number) => ({ name: p.label, value: [p[xk], p[yk]], itemStyle: { color: PALETTE[i % PALETTE.length] } })).filter((d: any) => d.value[0] != null && d.value[1] != null) }],
  })
  const errOpt = errs.data && {
    tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 50, right: 12, top: 36, bottom: 70 },
    xAxis: { type: 'category', data: [...new Set(errs.data.map((e: any) => e.dataset))], axisLabel: { rotate: 25, fontSize: 10 } }, yAxis: { type: 'value' },
    series: [...new Set(errs.data.map((e: any) => e.model))].flatMap((m: any, i) => [
      { name: `${m} FN`, type: 'bar', itemStyle: { color: PALETTE[i % PALETTE.length] }, data: [...new Set(errs.data.map((e: any) => e.dataset))].map((d: any) => errs.data.find((e: any) => e.model === m && e.dataset === d)?.false_negatives ?? null) },
      { name: `${m} FP`, type: 'bar', itemStyle: { color: PALETTE[i % PALETTE.length], opacity: 0.45 }, data: [...new Set(errs.data.map((e: any) => e.dataset))].map((d: any) => errs.data.find((e: any) => e.model === m && e.dataset === d)?.false_positives ?? null) }]),
  }
  const distOpt = dist.data && {
    tooltip: { trigger: 'item', formatter: (p: any) => `${p.data.dataset}<br/>${fmt(p.data.value[1])}` }, grid: { left: 50, right: 14, top: 20, bottom: 70 },
    xAxis: { type: 'category', data: Object.keys(dist.data.models), axisLabel: { rotate: 20 } }, yAxis: { type: 'value', min: 0 },
    series: [{ type: 'scatter', symbolSize: 12, data: Object.entries(dist.data.models).flatMap(([m, l]: any, i) => l.filter((x: any) => x.value !== null).map((x: any) => ({ dataset: x.dataset, value: [m, x.value], itemStyle: { color: PALETTE[i % PALETTE.length] } }))) }],
  }
  const durOpt = dist.data && {
    tooltip: { trigger: 'axis' }, legend: { top: 0 }, grid: { left: 50, right: 14, top: 36, bottom: 70 }, xAxis: { type: 'category', data: [...new Set(Object.values(dist.data.models).flatMap((l: any) => l.map((x: any) => x.dataset)))], axisLabel: { rotate: 25, fontSize: 10 } }, yAxis: { type: 'value', name: 'seconds' },
    series: Object.entries(dist.data.models).map(([m, l]: any, i) => ({ name: m, type: 'bar', itemStyle: { color: PALETTE[i % PALETTE.length] }, data: [...new Set(Object.values(dist.data.models).flatMap((ll: any) => ll.map((x: any) => x.dataset)))].map((d: any) => l.find((x: any) => x.dataset === d)?.duration_s ?? null) })),
  }
  return (
    <>
      <div className="page-h"><div><h1>Analytics</h1><div className="muted">Metrics, curves, and error analysis across all completed runs</div></div>
        <label className="check">Metric <select value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m}>{m}</option>)}</select></label></div>
      <Tabs value={tab} onChange={setTab} tabs={[{ key: 'trends', label: 'Regression timeline' }, { key: 'heatmap', label: 'Model × dataset' }, { key: 'tradeoff', label: 'Accuracy / speed / size' }, { key: 'errors', label: 'FP & FN' }, { key: 'distribution', label: 'Distributions' }]} />
      {tab === 'trends' && <Card title={`${metric} per experiment (macro over datasets) and per dataset`}>{trendOpt && trends.data.points.length ? <Chart option={trendOpt} height={380} /> : <Empty>No completed experiments.</Empty>}</Card>}
      {tab === 'heatmap' && <Card title={`${metric}: latest completed run for each model × dataset`}>{heatOpt ? <Chart option={heatOpt} height={Math.max(260, 120 + heat.data.models.length * 50)} /> : <Empty>No data.</Empty>}</Card>}
      {tab === 'tradeoff' && (trade.data?.points?.length ? <div className="grid g2">
        <Card title="Accuracy vs latency"><Chart option={scatter('latency_ms', 'Latency (ms)', 'metric', metric)} height={300} /></Card>
        <Card title="Model size vs accuracy"><Chart option={scatter('size_mb', 'Checkpoint size (MB)', 'metric', metric)} height={300} /></Card>
        <Card title="GPU memory vs throughput"><Chart option={scatter('peak_gpu_mb', 'Peak GPU memory (MB)', 'throughput_ips', 'Throughput (img/s)')} height={300} /></Card>
        <Card title="Parameters vs accuracy"><Chart option={scatter('num_params', 'Parameters', 'metric', metric)} height={300} /></Card>
      </div> : <Empty>No data.</Empty>)}
      {tab === 'errors' && <Card title="False negatives (solid) / false positives (light) — latest experiments">{errOpt && errs.data.length ? <Chart option={errOpt} height={380} /> : <Empty>No data.</Empty>}</Card>}
      {tab === 'distribution' && dist.data && <div className="grid g2"><Card title={`Dataset-wise ${metric} distribution`}>{distOpt && <Chart option={distOpt} height={320} />}</Card><Card title="Evaluation duration per dataset">{durOpt && <Chart option={durOpt} height={320} />}</Card></div>}
    </>
  )
}
