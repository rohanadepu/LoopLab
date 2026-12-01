import { Activity, CircleGauge, Gauge, Layers3, Sigma, Target, Zap } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { AccuracyChart, ComputeChart } from './charts'
import { BENCHMARKS, MODELS, depthMetrics, mflops, number, pct, pp, shortcutMetrics } from './data'
import type { BenchmarkData, DepthMetric, Scope } from './data'
import { Feedback, Panel, SelectField } from './ui'

function MetricCard({ icon: Icon, title, value, note, tone = '' }: {
  icon: LucideIcon; title: string; value: string; note: string; tone?: string
}) {
  return <article className="metric-card">
    <span className={`metric-icon ${tone}`}><Icon size={18} strokeWidth={1.8} /></span>
    <p>{title}</p><strong>{value}</strong><span>{note}</span>
  </article>
}

export function Overview({ data, scope, metrics, selectedDepth, onDepth, batch, setBatch, batches, comparison, setComparison, models }: {
  data: BenchmarkData; scope: Scope; metrics: DepthMetric[]; selectedDepth: number; onDepth: (depth: number) => void
  batch: number; setBatch: (value: number) => void; batches: number[]
  comparison: string; setComparison: (value: string) => void; models: string[]
}) {
  const selected = metrics.find(point => point.depth === selectedDepth)
  if (!selected) return <Feedback label="No measurements for these filters." />
  const compare = comparison && comparison !== scope.model ? depthMetrics(data, { ...scope, model: comparison }, batch) : []
  const shortcut = shortcutMetrics(data, scope.split).find(item => item.key !== 'train_majority')
  const first = metrics[0]
  const change = selected.accuracy - first.accuracy
  const label = MODELS[scope.model] ?? scope.model
  const compareLabel = MODELS[comparison] ?? comparison
  const points = (rows: DepthMetric[], name: string) => rows.flatMap(point => point.flops === null ? [] : [{
    x: point.flops / 1_000_000, y: point.accuracy, depth: point.depth,
    label: `${name} · ${point.depth} ${point.depth === 1 ? 'pass' : 'passes'}`,
  }])
  const selectedPoints = points(metrics, label)
  const interval = scope.model === 'looped' && scope.seed === null ? data.comparisons.find(row =>
    row.split === scope.split && row.contrast === 'mixed_max_vs_one' &&
    row.candidate_applications === selectedDepth && row.reference_applications === first.depth) : undefined
  return <>
    <div className="metric-grid">
      <MetricCard icon={Target} title="Exact-match accuracy" value={pct(selected.accuracy)} note={`${number(selected.correct)} of ${number(selected.count)} evaluations`} />
      <MetricCard icon={Activity} title="Change from shallowest" value={metrics.length > 1 ? pp(change) : '—'}
        note={metrics.length > 1 ? `Pass ${selectedDepth} compared with pass ${first.depth}` : 'Single evaluated depth'}
        tone={change >= 0 ? 'mint' : 'peach'} />
      <MetricCard icon={Sigma} title="Estimated forward work" value={selected.flops === null ? '—' : (selected.flops / 1_000_000).toFixed(2)}
        note={selected.flops === null ? 'No profile recorded' : `MFLOPs per example · pass ${selectedDepth}`} tone="blue" />
      <MetricCard icon={Gauge} title="Median forward latency" value={selected.milliseconds === null ? '—' : `${selected.milliseconds.toFixed(2)} ms`}
        note={`Batch size ${batch} · synchronized`} tone="peach" />
    </div>
    <div className="chart-grid">
      <Panel title="Accuracy by pass" description="Exact match on the selected split." extra={
        <SelectField label="Compare with" value={comparison === scope.model ? '' : comparison}
          options={[{ value: '', label: 'None' }, ...models.filter(model => model !== scope.model).map(value => ({ value, label: MODELS[value] ?? value }))]}
          onChange={setComparison} />
      }>
        <AccuracyChart metrics={metrics} comparison={compare} active={selectedDepth} control={shortcut?.accuracy} selectedLabel={label} comparisonLabel={compareLabel} />
        <div className="axis-caption">Block applications</div>
        <div className="legend">
          <span><i className="legend-line" />{label}</span>
          {compare.length > 0 && <span><i className="legend-line legend-compare" />{compareLabel}</span>}
          {shortcut && <span><i className="legend-line legend-shortcut" />{shortcut.name} · {pct(shortcut.accuracy)}</span>}
        </div>
      </Panel>
      <Panel title="Accuracy vs. compute" description="Estimated cost per example." extra={<div className="panel-icon"><Zap size={18} /></div>}>
        <ComputeChart series={[
          { name: label, color: '#275846', points: selectedPoints },
          ...(compare.length ? [{ name: compareLabel, color: '#a14930', points: points(compare, compareLabel) }] : []),
        ]} selected={selectedPoints.find(point => point.depth === selectedDepth)} />
        <div className="axis-caption">Estimated forward MFLOPs</div>
        <div className="legend"><span><i className="legend-dot" />{label}</span>
          {compare.length > 0 && <span><i className="color-dot" style={{ background: '#a14930' }} />{compareLabel}</span>}</div>
      </Panel>
    </div>
    {interval && <div className="insight">
      <CircleGauge size={19} aria-hidden="true" />
      <div><strong>Paired depth comparison</strong><span>{pp(interval.difference)} at pass {selectedDepth} versus pass {first.depth}, with a 95% interval of {pp(interval.ci95_low)} to {pp(interval.ci95_high)}.</span></div>
    </div>}
    <Panel title="Depth breakdown" className="breakdown" description={BENCHMARKS[scope.benchmark]?.note} extra={
      <SelectField label="Profile batch size" value={String(batch)} options={batches.map(value => ({ value: String(value), label: value === 1 ? '1 example' : `${value} examples` }))}
        onChange={value => setBatch(Number(value))} />
    }>
      <div className="table-wrap"><table>
        <thead><tr><th scope="col">Applications</th><th scope="col">Exact match</th><th scope="col">Correct / total</th>
          <th scope="col">Forward work</th><th scope="col">Median batch latency</th><th scope="col">Memory</th></tr></thead>
        <tbody>{metrics.map(point => <tr key={point.depth} className={point.depth === selectedDepth ? 'row-focus' : ''}>
          <td><button className="table-pass" type="button" onClick={() => onDepth(point.depth)} aria-pressed={point.depth === selectedDepth}><Layers3 size={15} /> Pass {point.depth}</button></td>
          <td className="numeric emph">{pct(point.accuracy)}</td><td className="numeric">{number(point.correct)} / {number(point.count)}</td>
          <td className="numeric">{point.flops === null ? '—' : mflops(point.flops)}</td>
          <td className="numeric">{point.milliseconds === null ? '—' : `${point.milliseconds.toFixed(3)} ms`}</td>
          <td className="numeric">{point.peakBytes !== null ? `${(point.peakBytes / 1048576).toFixed(2)} MiB peak`
            : point.liveBytes !== null ? `${(point.liveBytes / 1048576).toFixed(2)} MiB live` : '—'}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="panel-foot"><span>Each row reports one inference depth. Metal memory is a post-forward snapshot.</span><a className="text-link" href="#cases">Inspect individual cases</a></div>
    </Panel>
  </>
}
