import { Aperture, Database, FlaskConical, Info, Route } from 'lucide-react'
import { useState } from 'react'
import { ComputeChart, ProjectionChart } from './charts'
import { PASS_COLORS, SPLITS, dataUrl, mflops, number, pct, useResource } from './data'
import type { BenchmarkData, Manifest, Policy, Projection, Scope } from './data'
import { Feedback, Panel, SelectField } from './ui'

export function ActivationView({ scope }: { scope: Scope }) {
  const data = useResource<Projection>(`activations/${scope.benchmark}.json`)
  const [selected, setSelected] = useState('')
  const [difficulty, setDifficulty] = useState('')
  if (!data?.data) return <Feedback label="Loading activation projections…" error={data?.error} />
  if (!data.data.points.length) return <div className="empty">This snapshot has no recorded activations for this benchmark.</div>
  const points = data.data.points.filter(point => (scope.seed === null || point.seed === scope.seed) && (difficulty === '' || point.difficulty === Number(difficulty)))
  const original = data.data.points
  const difficulties = [...new Set(original.map(point => point.difficulty))].sort((a, b) => a - b)
  const unique = [...new Map(points.map(point => [`${point.seed}:${point.sample_id}`, point])).entries()]
  const chosen = points.filter(point => `${point.seed}:${point.sample_id}` === selected).sort((a, b) => a.application - b.application)
  const explained = data.data.explained_variance_ratio
  const passes = [...new Set(points.map(point => point.application))].sort((a, b) => a - b)
  return <>
    <div className="analysis-grid">
      <Panel title="Query-state projection" description="Shared PCA fit for all recorded passes and seeds in this benchmark." extra={<div className="panel-icon"><Aperture size={18} /></div>}>
        <div className="chart-controls">
          <SelectField label="Difficulty" value={difficulty} options={[{ value: '', label: 'All difficulties' }, ...difficulties.map(value => ({ value: String(value), label: String(value) }))]}
            onChange={value => { setDifficulty(value); setSelected('') }} />
          <SelectField label="Case trajectory" value={chosen.length ? selected : ''} options={[{ value: '', label: 'All recorded cases' },
            ...unique.map(([value, point]) => ({ value, label: `${point.sample_id.slice(0, 8)} · seed ${point.seed}` }))]} onChange={setSelected} />
        </div>
        <ProjectionChart points={points} chosen={chosen} colors={PASS_COLORS} axisLabels={[`PC1 · ${pct(explained[0])}`, `PC2 · ${pct(explained[1])}`]} />
        <div className="legend">
          {passes.map(pass => <span key={pass}><i className="color-dot" style={{ background: PASS_COLORS[pass] }} />Pass {pass}</span>)}
          {chosen.length > 0 && <span><i className="color-dot" style={{ background: '#251544' }} />Selected trajectory</span>}
        </div>
      </Panel>
      <Panel title="Projection details" description="Variable-depth model · In-range test" className="analysis-detail">
        <div className="variance"><span>Variance shown</span><strong>{pct(explained[0] + explained[1])}</strong></div>
        <dl className="detail-list"><div><dt>Recorded points</dt><dd>{number(points.length)}</dd></div><div><dt>Case and seed pairs</dt><dd>{number(unique.length)}</dd></div>
          <div><dt>PC1 variance</dt><dd>{pct(explained[0])}</dd></div><div><dt>PC2 variance</dt><dd>{pct(explained[1])}</dd></div></dl>
        {chosen.length > 0 && <><h3>Selected case</h3><p className="small"><code>{chosen[0].sample_id.slice(0, 8)}</code> · difficulty {chosen[0].difficulty}</p>
          <ol className="coordinates">{chosen.map(point => <li key={point.application}><strong>Pass {point.application}</strong><code>{point.x.toFixed(2)}, {point.y.toFixed(2)}</code></li>)}</ol></>}
        <p className="model-note"><Info size={16} />Use distances to compare projected geometry across passes. Explaining the mechanism requires a separate experiment.</p>
      </Panel>
    </div>
  </>
}

const policyName = (policy: Policy) => policy.fixed_depth === null ? 'Validation rule' : `Fixed ${policy.fixed_depth}`

export function PolicyView({ data, scope }: { data: BenchmarkData; scope: Scope }) {
  const policies = data.policies.results.filter(result => result.split === scope.split && result.seed === scope.seed)
  const replay = policies.find(result => result.fixed_depth === null)
  const fixed = policies.filter(result => result.fixed_depth !== null)
  const reference = fixed.find(result => result.fixed_depth === data.policies.fallback)
  const coordinate = (policy: Policy) => ({ x: policy.mean_flops / 1_000_000, y: policy.correct / policy.count, label: policyName(policy) })
  return <>
    <div className="analysis-grid">
      <Panel title="Accuracy versus budget" description={`Recorded predictions from the shared checkpoint · ${SPLITS[scope.split]}`} extra={<div className="panel-icon"><Route size={18} /></div>}>
        <ComputeChart series={[
          { name: 'Fixed depth', color: '#275846', points: fixed.map(coordinate) },
          { name: 'Validation rule', color: '#a14930', points: replay ? [coordinate(replay)] : [] },
        ]} />
        <div className="axis-caption">Mean estimated forward MFLOPs per example</div>
        <div className="legend"><span><i className="legend-dot" />Fixed depth</span><span><i className="color-dot" style={{ background: '#a14930' }} />Validation rule</span></div>
      </Panel>
      <Panel title="Validation depth rule" description="Exploratory replay" className="analysis-detail">
        {replay && <div className="variance"><span>Replay accuracy</span><strong>{pct(replay.correct / replay.count)}</strong></div>}
        {replay && reference && <dl className="detail-list"><div><dt>Mean passes</dt><dd>{replay.mean_applications.toFixed(2)}</dd></div>
          <div><dt>Forward work vs. fixed {reference.fixed_depth}</dt><dd>{pct(replay.mean_flops / reference.mean_flops)}</dd></div></dl>}
        <ol className="coordinates">{data.policies.rule.map(row => <li key={row.difficulty}><strong>Difficulty {row.difficulty}</strong><span>{row.applications} {row.applications === 1 ? 'pass' : 'passes'}</span></li>)}
          <li><strong>Unseen difficulty</strong><span>{data.policies.fallback} passes</span></li>
        </ol>
        <p className="small muted">Each difficulty uses the shallowest trained depth within {Math.round(data.policies.tolerance * 100)} percentage points of its best validation accuracy.</p>
        {scope.split === 'validation' && <p className="model-note"><Info size={16} />These cases were used to select the rule. Switch to a test split for held-out results.</p>}
      </Panel>
    </div>
    <Panel title="Policy breakdown" description="Exact matches and estimated forward work from the same cases.">
      <div className="table-wrap"><table>
        <thead><tr><th scope="col">Policy</th><th scope="col">Accuracy</th><th scope="col">Exact matches</th><th scope="col">Mean passes</th><th scope="col">Mean forward work</th></tr></thead>
        <tbody>{policies.map(policy => <tr key={policy.policy} className={policy.fixed_depth === null ? 'row-focus' : ''}>
          <td className="emph">{policyName(policy)}</td><td className="numeric">{pct(policy.correct / policy.count)}</td>
          <td className="numeric">{number(policy.correct)} / {number(policy.count)}</td><td className="numeric">{policy.mean_applications.toFixed(2)}</td>
          <td className="numeric">{mflops(policy.mean_flops)}</td>
        </tr>)}</tbody>
      </table></div>
      <div className="panel-foot">The replay uses recorded predictions and estimates forward work. It omits policy overhead and live latency.</div>
    </Panel>
  </>
}

export function Methodology({ manifest }: { manifest: Manifest }) {
  return <div className="method-grid">
    <Panel title="Measured snapshot" description="Phase 2 benchmark suite" extra={<div className="panel-icon"><Database size={18} /></div>}>
      <dl className="detail-list">
        <div><dt>Provenance</dt><dd>Measured</dd></div>
        <div><dt>Device</dt><dd>{manifest.environment.device.toUpperCase()}</dd></div>
        <div><dt>PyTorch</dt><dd>{manifest.environment.torch}</dd></div>
        <div><dt>Seeds</dt><dd>{manifest.seeds.join(', ')}</dd></div>
        <div><dt>Checkpoint IDs</dt><dd>{number(manifest.checkpoint_count)}</dd></div>
        <div><dt>Evaluation cases</dt><dd>{number(manifest.tables['cases.parquet'])}</dd></div>
        <div><dt>Predictions</dt><dd>{number(manifest.tables['predictions.parquet'])}</dd></div>
        <div><dt>Query vectors</dt><dd>{number(manifest.tables['activations.parquet'] ?? 0)}</dd></div>
      </dl>
      <a className="text-link" href={dataUrl('manifest.json')} download>Download snapshot metadata</a>
    </Panel>
    <Panel title="How to read the results" extra={<div className="panel-icon"><FlaskConical size={18} /></div>}>
      <div className="method-notes">
        <div><h3>Accuracy</h3><p>Exact-match counts use identical cases across model depths. Aggregate results pool the selected training seeds. Difficulty and length shifts occupy separate splits.</p></div>
        <div><h3>Compute and latency</h3><p>Forward MFLOPs estimate dense matrix work. Latency measures warmed, synchronized calls at the selected batch size. Short-input profiling also covers the in-range, harder-query, and validation sequence lengths.</p></div>
        <div><h3>Activations</h3><p>Each benchmark has one centered PCA fit across its recorded query-position states. Changing a filter reveals a subset of that same projection.</p></div>
        <div><h3>Policy replay</h3><p>The rule is calibrated on validation cases, then evaluated from recorded predictions. To assess generalization, view a test split.</p></div>
      </div>
    </Panel>
  </div>
}
