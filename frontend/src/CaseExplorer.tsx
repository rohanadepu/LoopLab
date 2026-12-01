import { Check, ChevronLeft, ChevronRight, Fingerprint, Search, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { BENCHMARKS, MODELS, SPLITS, number, useResource } from './data'
import type { Case, Cases, Scope } from './data'
import { Feedback, Panel, SelectField } from './ui'

const PAGE_SIZE = 10

export function displayTarget(benchmark: string, target: number): string {
  if (benchmark === 'graph_reachability') return target === 1 ? 'Reachable' : 'Unreachable'
  return benchmark === 'cycle_traversal' ? `Node ${target}` : String(target)
}

function InputDetails({ benchmark, item }: { benchmark: string; item: Case }) {
  const body = item.tokens.slice(0, -4)
  const query = item.tokens.at(-1)!
  switch (benchmark) {
    case 'arithmetic_chain':
      return <>
        <div className="query-row"><span>Start at <strong>{query[0]}</strong></span><span>Apply <strong>{item.difficulty}</strong> operations</span><span>Modulo <strong>5</strong></span></div>
        <div className="input-chips">{body.map(([operator, operand], index) => <span className={`input-chip ${index >= item.difficulty ? 'input-inactive' : ''}`} key={index}>{operator === 5 ? '+' : '×'} {operand}</span>)}</div>
        <p className="small muted">Faded instructions are outside the requested prefix.</p>
      </>
    case 'sequence_selection':
      return <>
        <div className="query-row"><span>Requested rank <strong>{item.difficulty}</strong></span></div>
        <div className="input-chips">{body.map(([value], index) => <span className="input-chip" key={index}>{value}</span>)}</div>
      </>
    case 'graph_reachability':
    case 'cycle_traversal':
      return <>
        <div className="query-row"><span>Start node <strong>{query[0]}</strong></span>
          <span>{benchmark === 'graph_reachability' ? <>Target node <strong>{query[1]}</strong></> : <>Follow <strong>{item.difficulty}</strong> hops</>}</span></div>
        <div className="input-chips">{body.map(([from, to], index) => <span className="input-chip" key={index}>{from} <span className="muted">→</span> {to}</span>)}</div>
      </>
    default:
      return <pre>{JSON.stringify(item.tokens)}</pre>
  }
}

function CaseDetail({ item, data, scope, depth, selectedIndices }: {
  item: Case; data: Cases; scope: Scope; depth: number; selectedIndices: number[]
}) {
  const allDepths = [...new Set(data.columns.filter(([model]) => model === scope.model).map(([, , pass]) => pass))].sort((a, b) => a - b)
  const correct = selectedIndices.filter(index => item.predictions[index] === item.target).length
  return <Panel className="case-detail" title="Case detail" description={`${MODELS[scope.model] ?? scope.model} · Pass ${depth}`}>
    <div className="case-identifier"><Fingerprint size={16} /><code title={item.sample_id}>{item.sample_id}</code></div>
    <div className="result-cards">
      <div><span>Expected answer</span><strong>{displayTarget(scope.benchmark, item.target)}</strong></div>
      <div className={correct === selectedIndices.length ? 'right' : 'wrong'}><span>Correct evaluations</span><strong>{correct} of {selectedIndices.length}</strong></div>
    </div>
    <h3>Model input</h3>
    <InputDetails benchmark={scope.benchmark} item={item} />
    <h3>Predictions across passes</h3>
    <div className="case-output-grid">
      {allDepths.map(pass => {
        const predictions = data.columns.flatMap(([model, seed, applications], index) =>
          model === scope.model && applications === pass && (scope.seed === null || scope.seed === seed) ? [{ seed, label: item.predictions[index] }] : [])
        return <div className={`case-output ${pass === depth ? 'case-output-focused' : ''}`} key={pass}>
          <strong>Pass {pass}</strong>
          {predictions.map(({ seed, label }) => <span key={seed} title={`Seed ${seed}`} className={label === item.target ? 'value-ok' : 'value-wrong'}>
            {label === item.target ? <Check size={13} /> : <X size={13} />} {displayTarget(scope.benchmark, label)}
            {scope.seed === null && <small>{seed}</small>}
          </span>)}
        </div>
      })}
    </div>
  </Panel>
}

export function CaseExplorer({ scope, depth, seeds }: { scope: Scope; depth: number; seeds: number[] }) {
  const resource = useResource<Cases>(`cases/${scope.benchmark}/${scope.split}.json`)
  const [status, setStatus] = useState('all')
  const [query, setQuery] = useState('')
  const [page, setPage] = useState(1)
  const [selected, setSelected] = useState<string | null>(null)
  const data = resource?.data
  const indices = useMemo(() => (data?.columns ?? []).flatMap(([model, seed, pass], index) =>
    model === scope.model && pass === depth && (scope.seed === null || seed === scope.seed) ? [index] : []),
  [data, scope.model, scope.seed, depth])
  if (!data) return <Feedback label="Loading recorded cases…" error={resource?.error} />
  const filtered = data.cases.map(item => ({
    item, hits: indices.filter(index => item.predictions[index] === item.target).length,
  })).filter(({ item, hits }) => {
    const matches = item.sample_id.includes(query.trim().toLowerCase())
    return matches && (status === 'all' || (status === 'correct' ? hits === indices.length : hits < indices.length))
  })
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const shownPage = Math.min(page, pages)
  const pageRows = filtered.slice((shownPage - 1) * PAGE_SIZE, shownPage * PAGE_SIZE)
  const active = pageRows.find(({ item }) => item.sample_id === selected)?.item ?? pageRows[0]?.item
  const selectedSeedCount = scope.seed === null ? seeds.length : 1
  return <div className="explorer-grid">
    <Panel title="Recorded predictions" description={`${SPLITS[scope.split]} · ${selectedSeedCount} ${selectedSeedCount === 1 ? 'seed' : 'seeds'} · Pass ${depth}`}>
      <div className="case-controls">
        <label className="field"><span className="field-label">Find case</span><span className="search-wrap"><Search size={16} /><input placeholder="Case ID" value={query} onChange={event => { setQuery(event.target.value); setPage(1) }} /></span></label>
        <SelectField label="Result" value={status} options={[
          { value: 'all', label: 'All outcomes' }, { value: 'correct', label: selectedSeedCount === 1 ? 'Correct' : 'All seeds correct' },
          { value: 'incorrect', label: selectedSeedCount === 1 ? 'Incorrect' : 'At least one miss' },
        ]} onChange={value => { setStatus(value); setPage(1) }} />
      </div>
      <div className="table-wrap"><table>
        <thead><tr><th scope="col">Case ID</th><th scope="col">Difficulty</th><th scope="col">Expected</th><th scope="col">Correct</th></tr></thead>
        <tbody>{pageRows.map(({ item, hits }) => <tr key={item.sample_id} className={item.sample_id === active?.sample_id ? 'row-focus' : ''}>
          <td><button type="button" onClick={() => setSelected(item.sample_id)} className="case-id-button" aria-pressed={item.sample_id === active?.sample_id} title={item.sample_id}>{item.sample_id.slice(0, 8)}</button></td>
          <td className="numeric">{item.difficulty} {BENCHMARKS[scope.benchmark]?.unit}</td>
          <td>{displayTarget(scope.benchmark, item.target)}</td>
          <td><span className={`result-chip ${hits === indices.length ? 'is-good' : 'is-warn'}`}>{hits}/{indices.length}</span></td>
        </tr>)}</tbody>
      </table></div>
      {filtered.length === 0 && <p className="empty">No cases match that search and outcome.</p>}
      <div className="pagination">
        <span>{filtered.length ? `${number((shownPage - 1) * PAGE_SIZE + 1)}–${number(Math.min(shownPage * PAGE_SIZE, filtered.length))} of ${number(filtered.length)} cases` : '0 matching cases'}</span>
        <div><button type="button" aria-label="Previous page" disabled={shownPage === 1} onClick={() => setPage(shownPage - 1)}><ChevronLeft size={17} /></button>
          <button type="button" aria-label="Next page" disabled={shownPage === pages} onClick={() => setPage(shownPage + 1)}><ChevronRight size={17} /></button></div>
      </div>
    </Panel>
    {active && <CaseDetail item={active} data={data} scope={scope} depth={depth} selectedIndices={indices} />}
  </div>
}
