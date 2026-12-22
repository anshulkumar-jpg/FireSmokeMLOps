import { useEffect, useMemo, useState } from 'react'
import { useApp } from '../app'
import { del, errMsg, fmt, get, post, put, when } from '../api'
import { Badge, Card, Chart, Empty, NoProject, PALETTE, Tabs, usePoll, downloadUrl } from '../components/ui'

const METRICS: [string, string][] = [['map50_95', 'mAP50–95'], ['map50', 'mAP50'], ['precision', 'Precision (best-F1)'], ['recall', 'Recall (best-F1)'], ['f1', 'F1 (best-F1)'],
  ['precision_fixed', 'Precision (fixed)'], ['recall_fixed', 'Recall (fixed)'], ['f1_fixed', 'F1 (fixed)'], ['latency_total_ms', 'Latency (ms)'], ['throughput_ips', 'Throughput (img/s)'],
  ['cm_false_negatives', 'False negatives'], ['cm_false_positives', 'False positives'], ['image_accuracy', 'Image-level accuracy']]
const LABEL = Object.fromEntries(METRICS)

export default function Comparisons() {
  const { projectId, toast, canEdit } = useApp()
  const [sel, setSel] = useState<string[]>([])
  const [mode, setMode] = useState('latest_compatible')
  const [n, setN] = useState(3)
  const [metric, setMetric] = useState('map50_95')
  const [dsFilter, setDsFilter] = useState<string[] | null>(null) // null = all datasets
  const [curveDs, setCurveDs] = useState('')
  const [q, setQ] = useState('')
  const [over, setOver] = useState(false)
  const [drag, setDrag] = useState<{ kind: 'sel' | 'avail'; id: string } | null>(null)
  const [tab, setTab] = useState('metrics')
  const [saved, setSaved] = useState<any[]>([])
  const [loadedDefault, setLoadedDefault] = useState<string | null>(null)

  const exps = usePoll(() => (projectId ? get(`/projects/${projectId}/experiments?limit=300`) : Promise.resolve([])), [projectId], 10000)
  const loadSaved = () => projectId && get(`/projects/${projectId}/comparisons`).then(setSaved).catch(() => {})
  const loadDefault = async (m = mode, k = n) => {
    if (!projectId) return
    const d = await get(`/projects/${projectId}/comparisons/default?mode=${m}&n=${k}`)
    setSel(d.experiment_ids)
    setDsFilter(null)
  }
  useEffect(() => { if (projectId && loadedDefault !== projectId) { setLoadedDefault(projectId); loadDefault().catch((e) => toast(errMsg(e), 'err')); loadSaved() } }, [projectId])

  const body = useMemo(() => ({ experiment_ids: sel, dataset_version_ids: dsFilter, include_per_class: true }), [sel, dsFilter])
  const cmp = usePoll(() => (projectId && sel.length ? post(`/projects/${projectId}/comparisons/data`, body) : Promise.resolve(null)), [projectId, JSON.stringify(body)], 0)
  const data = cmp.data
  useEffect(() => { if (data?.datasets?.length && !data.datasets.some((d: any) => d.id === curveDs)) setCurveDs(data.datasets[0].id) }, [data])
  const curves = usePoll(() => (projectId && sel.length && curveDs && ['curves', 'confusion', 'perclass'].includes(tab) ? post(`/projects/${projectId}/comparisons/curves`, { experiment_ids: sel, dataset_version_ids: [curveDs] }) : Promise.resolve(null)), [projectId, JSON.stringify(sel), curveDs, tab])

  if (!projectId) return <NoProject />
  const all = exps.data || []
  const avail = all.filter((e: any) => !sel.includes(e.id) && (!q || `run ${e.number} ${e.model_name} ${e.model_version} ${(e.tags || []).join(' ')} ${e.id}`.toLowerCase().includes(q.toLowerCase())))
  const byId: Record<string, any> = Object.fromEntries(all.map((e: any) => [e.id, e]))
  const add = (id: string) => setSel((s) => (s.includes(id) || s.length >= 20 ? s : [...s, id]))
  const remove = (id: string) => setSel((s) => s.filter((x) => x !== id))
  const reorder = (id: string, before: string) => setSel((s) => { const x = s.filter((i) => i !== id); const at = x.indexOf(before); x.splice(at < 0 ? x.length : at, 0, id); return x })
  const color = (i: number) => PALETTE[i % PALETTE.length]

  const onDropZone = (e: React.DragEvent) => { e.preventDefault(); setOver(false); if (drag?.kind === 'avail') add(drag.id); setDrag(null) }
  const save = async () => {
    const name = prompt('Name for this comparison')
    if (!name) return
    try { await post('/comparisons', { project_id: projectId, name, experiment_ids: sel, dataset_version_ids: dsFilter, metric }); toast('Comparison saved'); loadSaved() } catch (e) { toast(errMsg(e), 'err') }
  }
  const exportReport = async (format: string) => {
    try { const r = await post('/reports', { project_id: projectId, kind: 'comparison', ids: sel, format }); downloadUrl(r.url) } catch (e) { toast(errMsg(e), 'err') }
  }

  // ---- chart data ---------------------------------------------------------------------------------------
  const exs: any[] = data?.experiments || []
  const dsets: any[] = data?.datasets || []
  const val = (eid: string, did: string, k: string) => data?.cells?.[eid]?.[did]?.metrics?.[k] ?? null
  const lowerBetter = data?.lower_is_better?.includes(metric)
  const barOpt = (k: string, title?: string) => ({
    title: title ? { text: title, left: 'center', textStyle: { fontSize: 13 } } : undefined,
    tooltip: { trigger: 'axis', valueFormatter: (v: any) => (v === null || v === undefined ? 'unavailable' : fmt(v)) }, legend: { top: title ? 24 : 0, type: 'scroll' },
    grid: { left: 50, right: 12, top: title ? 56 : 36, bottom: 60 },
    xAxis: { type: 'category', data: [...dsets.map((d) => `${d.name} (${d.images ?? '?'} img)`), ...(data?.comparable && data.common_datasets.length ? ['Aggregate*'] : [])], axisLabel: { rotate: 25, fontSize: 10 } },
    yAxis: { type: 'value', min: 0 },
    series: exs.map((e, i) => ({ name: e.label, type: 'bar', itemStyle: { color: color(i) },
      data: [...dsets.map((d) => val(e.id, d.id, k)), ...(data?.comparable && data.common_datasets.length ? [data.aggregates[e.id]?.[k] ?? null] : [])] })),
  })
  const smallBar = (k: string) => ({
    title: { text: LABEL[k], left: 'center', textStyle: { fontSize: 13 } }, tooltip: { trigger: 'axis' }, grid: { left: 38, right: 10, top: 34, bottom: 24 },
    xAxis: { type: 'category', data: exs.map((e) => `#${e.number}`) }, yAxis: { type: 'value', min: 0, max: 1 },
    series: [{ type: 'bar', barWidth: '55%', data: exs.map((e, i) => ({ value: data.aggregates[e.id]?.[k] ?? null, itemStyle: { color: color(i) } })), label: { show: true, position: 'top', formatter: (p: any) => (p.value === null ? 'n/a' : fmt(p.value, 2)) } }],
  })
  const heatOpt = {
    tooltip: { formatter: (p: any) => `${exs[p.value[1]]?.label}<br/>${dsets[p.value[0]]?.name}<br/><b>${fmt(p.value[2])}</b>` },
    grid: { left: 150, right: 20, top: 10, bottom: 90 }, xAxis: { type: 'category', data: dsets.map((d) => d.name), axisLabel: { rotate: 30, fontSize: 10 } },
    yAxis: { type: 'category', data: exs.map((e) => e.label), inverse: true },
    visualMap: { min: 0, max: metric.startsWith('latency') || metric.startsWith('cm_') ? Math.max(1, ...exs.flatMap((e) => dsets.map((d) => val(e.id, d.id, metric) || 0))) : 1, orient: 'horizontal', left: 'center', bottom: 0, calculable: false, itemHeight: 90, inRange: { color: lowerBetter ? ['#16a34a', '#fde68a', '#fee2e2'] : ['#fee2e2', '#fde68a', '#16a34a'] } },
    series: [{ type: 'heatmap', label: { show: true, formatter: (p: any) => fmt(p.value[2], 2) }, data: exs.flatMap((e, i) => dsets.map((d, j) => [j, i, val(e.id, d.id, metric)]).filter((x: any) => x[2] !== null)) }],
  }
  const aggOf = (e: any, k: string) => data?.aggregates?.[e.id]?.[k] ?? null
  const tradeOpt = {
    tooltip: { formatter: (p: any) => `${p.data.name}<br/>${LABEL[metric] || metric}: ${fmt(p.data.value[1])}<br/>latency: ${fmt(p.data.value[0], 2)} ms` },
    grid: { left: 54, right: 20, top: 24, bottom: 44 }, xAxis: { type: 'value', name: 'Latency (ms / image)', nameLocation: 'middle', nameGap: 28 }, yAxis: { type: 'value', name: LABEL[metric] || metric, min: 0 },
    series: [{ type: 'scatter', symbolSize: 18, data: exs.map((e, i) => ({ name: e.label, value: [aggOf(e, 'latency_total_ms'), aggOf(e, metric)], itemStyle: { color: color(i) } })).filter((d) => d.value[0] !== null && d.value[1] !== null), label: { show: true, formatter: (p: any) => p.data.name.split(' · ')[0], position: 'right' } }],
  }
  const curveSeries = (kind: 'pr' | 'f1') => (curves.data || []).filter((c: any) => c.curves).map((c: any, i: number) => {
    const cv = c.curves
    const x = kind === 'pr' ? cv.precision_recall.recall : cv.px
    const ys = kind === 'pr' ? cv.precision_recall.precision : cv.f1
    const mean = x.map((_: any, k: number) => ys.reduce((a: number, row: number[]) => a + row[k], 0) / ys.length)
    return { name: c.label, type: 'line', showSymbol: false, itemStyle: { color: color((exs.findIndex((e) => e.id === c.experiment_id) + 100) % PALETTE.length) }, data: x.map((xv: number, k: number) => [xv, mean[k]]) }
  })
  const curveOpt = (kind: 'pr' | 'f1') => ({ tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 46, right: 14, top: 36, bottom: 40 },
    xAxis: { type: 'value', min: 0, max: 1, name: kind === 'pr' ? 'Recall' : 'Confidence', nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', min: 0, max: 1.02, name: kind === 'pr' ? 'Precision' : 'F1' }, series: curveSeries(kind) })
  const classNames = (() => {
    const names = new Set<string>()
    ;(curves.data || []).forEach((c: any) => c.run_id && Object.keys(data?.per_class?.[c.run_id] || {}).forEach((x) => names.add(x)))
    return [...names].slice(0, 30)
  })()
  // grouped bars: one metric, every class on the x axis, one bar per experiment (which model detects which class best)
  const classMetricOpt = (key: string) => ({ tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 46, right: 12, top: 36, bottom: 80 },
    xAxis: { type: 'category', data: classNames, axisLabel: { rotate: 35 } }, yAxis: { type: 'value', min: 0, max: 1 },
    series: (curves.data || []).map((c: any, i: number) => ({ name: c.label, type: 'bar', itemStyle: { color: color(i) }, label: { show: true, position: 'top', fontSize: 9, formatter: (p: any) => (p.value == null ? '' : Number(p.value).toFixed(2)) },
      data: classNames.map((nme) => data?.per_class?.[c.run_id]?.[nme]?.[key] ?? null) })) })
  // class-wise curves of ONE experiment: each line is a class
  const classCurveOpt = (c: any, kind: 'pr' | 'f1') => {
    const cv = c.curves
    if (!cv) return null
    const x = kind === 'pr' ? cv.precision_recall.recall : cv.px
    const ys = kind === 'pr' ? cv.precision_recall.precision : cv.f1
    return { tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 46, right: 14, top: 40, bottom: 40 },
      xAxis: { type: 'value', min: 0, max: 1, name: kind === 'pr' ? 'Recall' : 'Confidence', nameLocation: 'middle', nameGap: 26 }, yAxis: { type: 'value', min: 0, max: 1.02, name: kind === 'pr' ? 'Precision' : 'F1' },
      series: (cv.classes || []).map((cl: any, k: number) => { const nme = cl?.name ?? cl; return ({ name: kind === 'pr' ? `${nme} (AP50 ${(cv.precision_recall.ap50?.[k] ?? 0).toFixed(2)})` : String(nme), type: 'line', showSymbol: false, itemStyle: { color: color(k) }, data: x.map((xv: number, j: number) => [xv, ys[k][j]]) }) }) }
  }
  const classAp = (() => {
    const names = new Set<string>()
    ;(curves.data || []).forEach((c: any) => c.run_id && Object.keys(data?.per_class?.[c.run_id] || {}).forEach((x) => names.add(x)))
    const list = [...names].slice(0, 30)
    return { tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 46, right: 12, top: 36, bottom: 70 }, xAxis: { type: 'category', data: list, axisLabel: { rotate: 30 } }, yAxis: { type: 'value', min: 0, max: 1 },
      series: (curves.data || []).map((c: any, i: number) => ({ name: c.label, type: 'bar', itemStyle: { color: color(i) }, data: list.map((nme) => data?.per_class?.[c.run_id]?.[nme]?.ap50_95 ?? null) })) }
  })()
  const errOpt = {
    tooltip: { trigger: 'axis' }, legend: { top: 0, type: 'scroll' }, grid: { left: 50, right: 12, top: 36, bottom: 60 },
    xAxis: { type: 'category', data: dsets.map((d) => d.name), axisLabel: { rotate: 25, fontSize: 10 } }, yAxis: { type: 'value' },
    series: exs.flatMap((e, i) => [{ name: `${e.label} FN`, type: 'bar', stack: e.id, itemStyle: { color: color(i) }, data: dsets.map((d) => val(e.id, d.id, 'cm_false_negatives')) },
      { name: `${e.label} FP`, type: 'bar', stack: e.id, itemStyle: { color: color(i), opacity: 0.45 }, data: dsets.map((d) => val(e.id, d.id, 'cm_false_positives')) }]),
  }
  const toggleDs = (id: string) => { const cur = dsFilter ?? dsets.map((d) => d.id); setDsFilter(cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]) }
  const allDs = usePoll(() => (projectId ? get(`/projects/${projectId}/dataset-versions`) : Promise.resolve([])), [projectId])

  return (
    <>
      <div className="page-h">
        <div><h1>Compare experiments</h1><div className="muted">{sel.length} selected · latest {n} compatible completed runs by default; drag any run into the list</div></div>
        <div className="row">
          {saved.length > 0 && <select aria-label="Saved comparisons" value="" onChange={(e) => { const c = saved.find((x) => x.id === e.target.value); if (c) { setSel(c.experiment_ids); setDsFilter(c.dataset_version_ids); setMetric(c.metric || 'map50_95') } }}><option value="">Saved comparisons…</option>{saved.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select>}
          {canEdit && <button className="btn" disabled={!sel.length} onClick={save}>Save comparison</button>}
          <button className="btn" disabled={!sel.length} onClick={() => exportReport('pdf')}>PDF</button><button className="btn" disabled={!sel.length} onClick={() => exportReport('csv')}>CSV</button><button className="btn" disabled={!sel.length} onClick={() => exportReport('json')}>JSON</button>
        </div>
      </div>
      <div className="cmp-layout">
        <div className="stack">
          <Card title={`Selected runs (${sel.length})`} actions={<div className="row"><select value={mode} onChange={(e) => { setMode(e.target.value); loadDefault(e.target.value, n) }} aria-label="selection mode"><option value="latest_compatible">Latest compatible</option><option value="latest">Latest in project</option></select>
            <select value={n} onChange={(e) => { setN(+e.target.value); loadDefault(mode, +e.target.value) }} aria-label="count">{[2, 3, 4, 5, 8].map((v) => <option key={v}>{v}</option>)}</select></div>}>
            <div className={`dropzone ${over ? 'over' : ''}`} onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={onDropZone} data-testid="dropzone">
              {sel.length === 0 && <div className="muted small" style={{ padding: 16, textAlign: 'center' }}>Drop runs here</div>}
              {sel.map((id, i) => { const e = byId[id]; return (
                <div key={id} className={`runchip ${drag?.id === id ? 'dragging' : ''}`} draggable onDragStart={() => setDrag({ kind: 'sel', id })} onDragEnd={() => setDrag(null)}
                  onDragOver={(ev) => ev.preventDefault()} onDrop={(ev) => { ev.preventDefault(); ev.stopPropagation(); setOver(false); if (drag?.kind === 'sel' && drag.id !== id) reorder(drag.id, id); else if (drag?.kind === 'avail') { add(drag.id); reorder(drag.id, id) } setDrag(null) }}>
                  <span className="handle">⋮⋮</span><span className="swatch" style={{ background: color(i) }} />
                  <div className="grow"><b>{e ? `Run ${e.number}` : 'Run'}</b> · {e ? `${e.model_name} ${e.model_version}` : id.slice(0, 6)}<div className="muted small">{e ? `${e.counts?.total ?? '?'} datasets · ${e.tags?.join(', ') || 'no tags'}` : ''}</div></div>
                  <button className="btn ghost sm" aria-label="Remove run" onClick={() => remove(id)}>✕</button>
                </div>) })}
            </div>
          </Card>
          <Card title="Add another run">
            <input style={{ width: '100%', marginBottom: 8 }} placeholder="Search by model, version, run ID, or tag" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search runs" />
            <div style={{ maxHeight: 340, overflow: 'auto' }}>
              {avail.length === 0 && <div className="muted small">No more runs.</div>}
              {avail.map((e: any) => (
                <div key={e.id} className={`runchip ${drag?.id === e.id ? 'dragging' : ''}`} draggable onDragStart={() => setDrag({ kind: 'avail', id: e.id })} onDragEnd={() => setDrag(null)}>
                  <span className="handle">⋮⋮</span>
                  <div className="grow"><b>Run {e.number}</b> · {e.model_name} {e.model_version} <Badge status={e.status} /><div className="muted small">{e.counts?.total} datasets · {when(e.created_at)}</div></div>
                  <button className="btn sm" aria-label={`Add run ${e.number}`} onClick={() => add(e.id)} disabled={e.status !== 'completed' && e.status !== 'partial'}>+</button>
                </div>))}
            </div>
          </Card>
          <Card title="Datasets">
            <div className="row"><button className="btn sm" onClick={() => setDsFilter(null)}>All</button><span className="muted small">{dsFilter ? `${dsFilter.length} selected` : 'all datasets'}</span></div>
            <div style={{ maxHeight: 220, overflow: 'auto', marginTop: 6 }}>
              {(dsets.length ? dsets : (allDs.data || [])).map((d: any) => <label key={d.id} className="check"><input type="checkbox" checked={!dsFilter || dsFilter.includes(d.id)} onChange={() => toggleDs(d.id)} />{d.name} {d.version}</label>)}
            </div>
          </Card>
        </div>
        <div className="stack">
          {(data?.warnings || []).map((w: any, i: number) => <div key={i} className={`alert ${w.level}`}><b>{w.code.replace(/_/g, ' ')}</b> — {w.message}</div>)}
          {!sel.length && <Empty>Select at least one completed run to compare.</Empty>}
          {data && (
            <>
              <div className="row"><label className="check">Metric <select value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
                <span className="muted small">{data.aggregate_note}. Per-dataset scores are always shown; “n/a” means unavailable, not zero.</span></div>
              <Tabs value={tab} onChange={setTab} tabs={[{ key: 'metrics', label: 'Metric comparison' }, { key: 'table', label: 'Per-dataset table' }, { key: 'heatmap', label: 'Model × dataset heatmap' }, { key: 'curves', label: 'PR / F1 curves' }, { key: 'confusion', label: 'Confusion matrices' }, { key: 'perclass', label: 'Per-class AP' }, { key: 'errors', label: 'FP / FN' }, { key: 'tradeoff', label: 'Accuracy vs speed' }]} />
              {tab === 'metrics' && (
                <>
                  <Card title={LABEL[metric] || metric}><Chart option={barOpt(metric)} height={340} /></Card>
                  {data.comparable && <div className="grid g4">{['map50_95', 'precision', 'recall', 'f1'].map((k) => <Card key={k}><Chart option={smallBar(k)} height={220} /></Card>)}</div>}
                </>
              )}
              {tab === 'table' && (
                <Card><div className="tbl-wrap"><table className="heat"><thead><tr><th>Dataset</th><th className="num">Images</th><th className="num">Instances</th>{exs.map((e, i) => <th key={e.id} className="num"><span className="swatch" style={{ background: color(i) }} /> {e.label}</th>)}</tr></thead>
                  <tbody>{dsets.map((d) => (
                    <tr key={d.id}><td>{d.name} {d.version}</td><td className="num">{d.images}</td><td className="num">{d.instances}</td>
                      {exs.map((e) => { const c = data.cells[e.id]?.[d.id]; const v = c?.metrics?.[metric]; const vals = exs.map((x) => val(x.id, d.id, metric)).filter((x) => x !== null); const best = vals.length > 1 ? (lowerBetter ? Math.min(...vals) : Math.max(...vals)) : null
                        return <td key={e.id} className={`num ${v === null || v === undefined ? 'na' : ''}`} style={v !== null && v === best ? { fontWeight: 700, color: 'var(--ok)' } : undefined}>{c ? (c.status !== 'completed' ? <Badge status={c.status} /> : fmt(v)) : 'n/a'}</td> })}</tr>))}
                    <tr><td><b>Aggregate*</b></td><td /><td />{exs.map((e) => <td key={e.id} className="num"><b>{data.comparable && data.common_datasets.length ? fmt(data.aggregates[e.id]?.[metric]) : 'n/a'}</b></td>)}</tr></tbody></table></div>
                  <div className="muted small">*{data.aggregate_note}</div></Card>
              )}
              {tab === 'heatmap' && <Card title={LABEL[metric]}><Chart option={heatOpt} height={Math.max(200, 100 + exs.length * 46)} /></Card>}
              {['curves', 'confusion', 'perclass'].includes(tab) && (
                <div className="row"><label className="check">Dataset <select value={curveDs} onChange={(e) => setCurveDs(e.target.value)}>{dsets.map((d) => <option key={d.id} value={d.id}>{d.name} {d.version}</option>)}</select></label><span className="muted small">Curves and matrices are dataset-specific; pick one dataset.</span></div>
              )}
              {tab === 'curves' && <div className="grid g2"><Card title="Precision–recall (mean over classes)"><Chart option={curveOpt('pr')} height={320} /></Card><Card title="F1–confidence (mean over classes)"><Chart option={curveOpt('f1')} height={320} /></Card></div>}
              {tab === 'confusion' && <div className="grid g2">{(curves.data || []).map((c: any) => c.confusion ? <Card key={c.experiment_id} title={c.label}><ConfusionHeat cm={c.confusion} /></Card> : <Card key={c.experiment_id} title={c.label}><Empty>No confusion matrix.</Empty></Card>)}</div>}
              {tab === 'perclass' && (
                <>
                  <Card title="Per-class AP50–95"><Chart option={classAp} height={340} /></Card>
                  <div className="grid g2">
                    <Card title="Per-class recall (fixed operating point) — how many objects of each class are found"><Chart option={classMetricOpt('recall_fixed')} height={340} /></Card>
                    <Card title="Per-class precision (fixed operating point) — how many detections are correct"><Chart option={classMetricOpt('precision_fixed')} height={340} /></Card>
                  </div>
                  <Card title="Per-class F1 (fixed operating point)"><Chart option={classMetricOpt('f1_fixed')} height={340} /></Card>
                  {(curves.data || []).map((c: any) => { const pr = classCurveOpt(c, 'pr'); const f1 = classCurveOpt(c, 'f1'); return pr && f1 ? (
                    <div className="grid g2" key={c.experiment_id}>
                      <Card title={`${c.label} — class-wise precision–recall`}><Chart option={pr} height={340} /></Card>
                      <Card title={`${c.label} — class-wise F1–confidence`}><Chart option={f1} height={340} /></Card>
                    </div>) : null })}
                </>
              )}
              {tab === 'errors' && <Card title="False negatives (solid) and false positives (light) at the fixed operating point"><Chart option={errOpt} height={340} /></Card>}
              {tab === 'tradeoff' && <Card title="Accuracy vs inference speed (aggregate over common datasets)"><Chart option={tradeOpt} height={340} /></Card>}
            </>
          )}
        </div>
      </div>
    </>
  )
}

function ConfusionHeat({ cm }: { cm: any }) {
  const active = cm.labels.map((_: any, i: number) => i).filter((i: number) => cm.matrix[i].some((v: number) => v > 0) || cm.matrix.some((r: number[]) => r[i] > 0) || i === cm.labels.length - 1)
  const labels = active.map((i: number) => cm.labels[i])
  const data = active.flatMap((i: number, y: number) => active.map((j: number, x: number) => [x, y, cm.matrix[i][j]])).filter((d: any) => d[2] > 0)
  const opt = { tooltip: { formatter: (p: any) => `GT ${labels[p.value[1]]} → pred ${labels[p.value[0]]}: ${p.value[2]}` }, grid: { left: 80, right: 10, top: 6, bottom: 70 },
    xAxis: { type: 'category', data: labels, axisLabel: { rotate: 40, fontSize: 10 } }, yAxis: { type: 'category', data: labels, inverse: true, axisLabel: { fontSize: 10 } },
    visualMap: { min: 0, max: Math.max(1, ...data.map((d: any) => d[2])), show: false, inRange: { color: ['#f1f5f9', '#2563eb'] } }, series: [{ type: 'heatmap', data, label: { show: labels.length <= 14 } }] }
  return <Chart option={opt} height={Math.max(240, labels.length * 26 + 100)} />
}
