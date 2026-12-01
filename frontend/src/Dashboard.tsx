import { Activity, Aperture, BookOpen, ChartNoAxesCombined, ChevronRight, Database, PanelsTopLeft, Search, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import type { LucideIcon } from 'lucide-react'
import { ActivationView, Methodology, PolicyView } from './AnalysisViews'
import { CaseExplorer } from './CaseExplorer'
import { Overview } from './Overview'
import { ResearchBrand } from './ResearchBrand'
import { BENCHMARKS, MODELS, SPLITS, depthMetrics, number, useResource } from './data'
import type { BenchmarkData, Manifest, Scope } from './data'
import { Feedback, PassPicker, SelectField } from './ui'

type View = 'benchmarks' | 'cases' | 'activations' | 'policies' | 'methodology'

const NAV: { id: View; name: string; icon: LucideIcon }[] = [
  { id: 'benchmarks', name: 'Depth & compute', icon: PanelsTopLeft },
  { id: 'cases', name: 'Case explorer', icon: Search },
  { id: 'activations', name: 'Activations', icon: Aperture },
  { id: 'policies', name: 'Depth policies', icon: SlidersHorizontal },
  { id: 'methodology', name: 'Methodology', icon: BookOpen },
]

const HEADLINES: Record<View, [string, string]> = {
  benchmarks: ['Depth vs. performance', 'Compare accuracy, compute, and latency across repeated transformer passes.'],
  cases: ['Case explorer', 'Inspect individual predictions and see where the same model changes its answer.'],
  activations: ['Activation trajectories', 'Explore how the query representation moves across repeated passes.'],
  policies: ['Depth policies', 'Replay fixed budgets and a validation-based depth rule on recorded predictions.'],
  methodology: ['Methodology & data', 'Check how the models were trained, scored, and compared.'],
}

export default function Dashboard({ view }: { view: View }) {
  const [selectedScope, setScope] = useState<Scope>({
    benchmark: 'arithmetic_chain', split: 'test_id', model: 'looped', seed: null,
  })
  const [depth, setDepth] = useState(4)
  const [batch, setBatch] = useState(1)
  const [comparison, setComparison] = useState('untied_train_compute_match')
  const manifest = useResource<Manifest>('manifest.json')
  const details = manifest?.data
  const scope = details && !details.benchmarks.includes(selectedScope.benchmark)
    ? { ...selectedScope, benchmark: details.benchmarks[0] }
    : selectedScope
  const benchmarkData = useResource<BenchmarkData>(
    manifest?.data && view !== 'methodology' ? `benchmarks/${scope.benchmark}.json` : null,
  )
  const active = NAV.find(item => item.id === view)!
  const data = benchmarkData?.data
  const metrics = data ? depthMetrics(data, scope, batch) : []
  const depths = metrics.map(point => point.depth)
  const selectedDepth = depths.includes(depth) ? depth : (depths.at(-1) ?? depth)
  const relevantSplit = view === 'benchmarks' || view === 'cases' || view === 'policies'
  const relevantModel = view === 'benchmarks' || view === 'cases'
  const experimentDate = details ? new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'America/Denver' }).format(new Date(details.created_at_utc)) : ''

  return (
    <div className="shell dashboard-shell">
      <a className="skip-link" href="#content" onClick={event => {
        event.preventDefault()
        document.getElementById('content')?.focus()
      }}>Skip to content</a>
      <aside className="sidebar">
        <ResearchBrand />
        <nav aria-label="LoopScope views" className="navigation">
          {NAV.map(({ id, name, icon: Icon }) => (
            <a key={id} href={`#${id}`} aria-current={view === id ? 'page' : undefined} className={`nav-link ${view === id ? 'nav-active' : ''}`}>
              <Icon size={18} strokeWidth={1.85} aria-hidden="true" /><span>{name}</span>
            </a>
          ))}
        </nav>
        <div className="side-foot">
          <Database size={18} aria-hidden="true" />
          <div><strong>Phase 2 snapshot</strong><span>{details ? `${number(details.checkpoint_count)} checkpoints` : 'Recorded experiments'}</span></div>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="breadcrumb"><span>LoopScope</span><ChevronRight size={14} aria-hidden="true" /><strong>{active.name}</strong></div>
          <div className="top-detail"><span className="top-date">{experimentDate}</span><span className="status"><span className="status-dot" />Measured data</span></div>
        </header>

        <main className="content" id="content" tabIndex={-1}>
          <div className="hero">
            <div className="hero-content">
              <span className="hero-meta"><Activity size={16} /> PHASE 2 EXPERIMENTS</span>
              <h1>{HEADLINES[view][0]}</h1><p>{HEADLINES[view][1]}</p>
            </div>
            <div className="hero-art" aria-hidden="true"><div /><div /><div /><div /><div /></div>
            {details && <div className="hero-details"><ChartNoAxesCombined size={20} /><span>{details.benchmarks.length} benchmarks<br /><strong>{details.seeds.length} training seeds</strong></span></div>}
          </div>

          {!details ? <Feedback error={manifest?.error} label="Loading measured snapshot…" /> : view === 'methodology' ? <Methodology manifest={details} /> : <>
            <section className={`filters ${relevantModel ? 'filters-wide' : ''}`} aria-label="Experiment filters">
              <SelectField label="Benchmark" value={scope.benchmark} options={details.benchmarks.map(value => ({ value, label: BENCHMARKS[value]?.name ?? value }))} onChange={benchmark => setScope(previous => ({ ...previous, benchmark }))} />
              {relevantSplit && <SelectField label="Dataset split" value={scope.split} options={details.splits.map(value => ({ value, label: SPLITS[value] ?? value }))} onChange={split => setScope(previous => ({ ...previous, split }))} />}
              {relevantModel && <SelectField label="Model" value={scope.model} options={details.models.map(value => ({ value, label: MODELS[value] ?? value }))} onChange={model => setScope(previous => ({ ...previous, model }))} />}
              <SelectField label="Training seed" value={scope.seed === null ? '' : String(scope.seed)} options={[
                { value: '', label: `All ${details.seeds.length} seeds` },
                ...details.seeds.map(seed => ({ value: String(seed), label: String(seed) })),
              ]} onChange={seed => setScope(previous => ({ ...previous, seed: seed === '' ? null : Number(seed) }))} />
              {relevantModel && depths.length > 0 && <PassPicker depths={depths} active={selectedDepth} onChange={setDepth} />}
            </section>
            {view === 'activations'
              ? <ActivationView key={scope.benchmark} scope={scope} />
              : !data
                ? <Feedback error={benchmarkData?.error} label="Loading benchmark results…" />
                : view === 'benchmarks'
                  ? <Overview data={data} scope={scope} metrics={metrics} selectedDepth={selectedDepth} onDepth={setDepth}
                      batch={batch} setBatch={setBatch} batches={details.profile_batch_sizes}
                      comparison={comparison} setComparison={setComparison} models={details.models} />
                  : view === 'cases'
                    ? <CaseExplorer key={`${scope.benchmark}/${scope.split}/${scope.model}/${scope.seed}/${selectedDepth}`}
                        scope={scope} depth={selectedDepth} seeds={details.seeds} />
                    : <PolicyView data={data} scope={scope} />}
          </>}
          <footer className="main-foot"><span>LoopLab · Measured research results</span><a href="#methodology">Data and methods</a></footer>
        </main>
      </div>
    </div>
  )
}
