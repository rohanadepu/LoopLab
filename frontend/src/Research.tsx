import { Circle, Diamond, Pause, Play, Square } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { artifact, policies, report, rescue, study, studySplits } from './researchData'
import { ResearchBrand } from './ResearchBrand'

const integer = new Intl.NumberFormat('en-US')
const workNumber = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 })
const percent = (value: number) => (value * 100).toFixed(1) + '%'
const policyReport = 'inkling-completed-depth'
const testArtifact = 'inkling-completed-depth-test.json'

function Source({ name, children }: { name: string; children: ReactNode }) {
  return <a className="research-link" href={report(name)}>{children}</a>
}

function LoopDiagram() {
  const [shared, setShared] = useState(true)
  const [pass, setPass] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [reduced, setReduced] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches)

  useEffect(() => {
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)')
    const change = () => {
      setReduced(preference.matches)
      if (preference.matches) setPlaying(false)
    }
    preference.addEventListener('change', change)
    return () => preference.removeEventListener('change', change)
  }, [])
  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => setPass(value => value % 3 + 1), 1250)
    return () => window.clearInterval(timer)
  }, [playing])

  function selectPass(value: number) {
    setPlaying(false)
    setPass(value)
  }

  return <figure className="loop-figure">
    <div className="loop-top">
      <span className="research-kicker">Illustrative architecture</span>
      <div className="loop-tabs" role="group" aria-label="Transformer architecture">
        <button type="button" onClick={() => setShared(true)} aria-pressed={shared}>Shared</button>
        <button type="button" onClick={() => setShared(false)} aria-pressed={!shared}>Untied</button>
      </div>
    </div>
    <svg className="loop-svg" viewBox="0 0 460 232" role="img" aria-labelledby="diagram-title diagram-description">
      <title id="diagram-title">{shared ? 'Shared-weight loop' : 'Untied transformer stack'}</title>
      <desc id="diagram-description">An encoded input reaches three successive block applications and a prediction. {shared ? 'The same block weights are used in all three passes.' : 'Each layer has its own block weights.'}</desc>
      <defs>
        <marker id="state-arrow" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto" markerUnits="userSpaceOnUse">
          <path d="M1 1L5 3L1 5" fill="none" stroke="currentColor" strokeWidth="1.2"/>
        </marker>
      </defs>
      <path className="loop-backbone" d="M81 133h298" />
      {[0, 1].map(index => <path className={pass > index + 1 ? 'state-path traversed' : 'state-path'} key={index}
        d={`M${156 + 109 * index} 133h36`} markerEnd="url(#state-arrow)" />)}
      <path className="state-path" d="M35 133h48" markerEnd="url(#state-arrow)" />
      <path className={pass === 3 ? 'state-path traversed' : 'state-path'} d="M375 133h53" markerEnd="url(#state-arrow)" />
      <text className="diagram-small" x="7" y="153">Input</text>
      <text className="diagram-small" x="389" y="153">Readout</text>
      {shared && <>
        <path className="weight-rail" d="M121 95V59H339V95M230 68V95" />
        <rect className="weight-label" x="141" y="34" width="178" height="34" rx="3" />
        <text className="diagram-weight" x="230" y="56" textAnchor="middle">One set of weights</text>
      </>}
      {!shared && [0, 1, 2].map(index => <g key={index}>
        <path className="weight-rail" d={`M${121 + index * 109} 68v27`}/>
        <rect className="weight-label" x={80 + index * 109} y="34" width="82" height="34" rx="3" />
        <text className="diagram-weight" x={121 + index * 109} y="56" textAnchor="middle">W{index + 1}</text>
      </g>)}
      {[1, 2, 3].map((step, index) => <g className={pass === step ? 'diagram-block is-current' : 'diagram-block'} key={step} transform={`translate(${86 + index * 109},98)`}>
        <rect className="block-glow" x="-5" y="-5" width="80" height="80" rx="10" />
        <rect className="block-face" width="70" height="70" rx="7" />
        <path className="block-trace" d="M13 46h10l9-20 10 16 7-8h8" />
        <circle className="block-node" cx="13" cy="46" r="2.7" /><circle className="block-node" cx="57" cy="34" r="2.7" />
        <text className="diagram-small block-caption" x="35" y="93" textAnchor="middle">{shared ? 'Pass' : 'Layer'} {step}</text>
      </g>)}
    </svg>
    <figcaption className="loop-caption">
      <div className="loop-controls">
        {!reduced && <button className="loop-play" type="button" aria-pressed={playing} onClick={() => setPlaying(value => !value)}>
          {playing ? <Pause size={15} aria-hidden="true" /> : <Play size={15} aria-hidden="true" />}{playing ? 'Pause' : 'Play'}
        </button>}
        <div role="group" aria-label="Diagram step" className="step-buttons">
          {[1, 2, 3].map(step => <button key={step} type="button" aria-label={`${shared ? 'Pass' : 'Layer'} ${step}`} aria-pressed={step === pass} onClick={() => selectPass(step)}>{step}</button>)}
        </div>
      </div>
      <span aria-live={playing ? 'off' : 'polite'}>{shared ? `Pass ${pass} applies the same block to the updated state.` : `Layer ${pass} applies its own learned weights.`}</span>
    </figcaption>
  </figure>
}

function PolicyChart() {
  const [activeId, setActiveId] = useState('router')
  const active = policies.find(policy => policy.id === activeId)!
  const x = (work: number) => 46 + (work - 14000) / 18000 * 426
  const y = (solved: number) => 204 - (solved - 9) / 7 * 172
  const keys = [14000, 18000, 22000, 26000, 30000]
  const fixed = policies.filter(policy => policy.kind === 'fixed')
  return <figure className="policy-figure">
    <div className="policy-plot">
      <p className="plot-axis-title">Prompts solved <span>/ {study.heldOut}</span></p>
      <svg viewBox="0 0 490 240" role="img" aria-labelledby="plot-title plot-desc">
        <title id="plot-title">Accuracy versus estimated work on 16 held-out prompts</title>
        <desc id="plot-desc">Fixed 1, 2 and 3 solve 10, 15 and 16 prompts. The frozen routers solve 15 at less work than fixed 2. The hindsight oracle solves 16 at less work than fixed 3. Exact values are available in the policy selector.</desc>
        {[10, 12, 14, 16].map(value => <g key={value}><path className="plot-grid" d={`M46 ${y(value)}H472`} /><text x="32" y={y(value) + 4} textAnchor="end">{value}</text></g>)}
        {keys.map(value => <g key={value}><path className="plot-grid plot-grid-vertical" d={`M${x(value)} 32V204`} /><text x={x(value)} y="227" textAnchor="middle">{value / 1000}k</text></g>)}
        <path className="plot-frame" d="M46 32v172h426" />
        <polyline className="plot-fixed-line" points={fixed.map(point => `${x(point.work)},${y(point.solved)}`).join(' ')} />
        {policies.map((policy, index) => {
          const px = x(policy.work)
          const py = y(policy.solved)
          return <g key={policy.id} className={`plot-point kind-${policy.kind}`} transform={`translate(${px},${py})`}>
            {activeId === policy.id && <circle className="plot-focus" r="14" />}
            {policy.kind === 'router' ? <rect x="-6" y="-6" width="12" height="12" rx="1" />
              : policy.kind === 'oracle' ? <path d="M0 -8 8 0 0 8 -8 0Z" /> : <circle r="6" />}
            {policy.kind === 'fixed' && <text x="13" y={index === 2 ? 19 : -10}>{index + 1}</text>}
          </g>
        })}
      </svg>
      <p className="plot-axis-title plot-axis-x">Mean estimated work <span>· layer-token operations</span></p>
    </div>
    <div className="policy-select">
      <div role="group" aria-label="Select a measured policy" className="policy-options">
        {policies.map(policy => {
          const Icon = policy.kind === 'router' ? Square : policy.kind === 'oracle' ? Diamond : Circle
          return <button type="button" key={policy.id} aria-pressed={policy.id === activeId} onClick={() => setActiveId(policy.id)}>
            <Icon className={`policy-icon kind-${policy.kind}`} size={13} aria-hidden="true" />
            <span>{policy.label}</span><b>{policy.solved}/{study.heldOut}</b>
          </button>
        })}
      </div>
      <div className="policy-detail" aria-live="polite">
        <strong>{workNumber.format(active.work)}</strong><span>mean estimated work</span>
        <p>{active.description}</p>
        {active.seconds !== null && <span>{active.seconds.toFixed(2)} s mean native request time</span>}
      </div>
    </div>
  </figure>
}

function CaseReplay() {
  const [pass, setPass] = useState(1)
  const answer = rescue.passes.find(row => row.requested_depth === pass)!
  return <div className="replay">
    <div className="replay-code">
      <div className="replay-label"><span>Python prompt</span><code>{rescue.id}</code></div>
      <p>What integer does this Python 3 program print? Give only that integer in your final answer.</p>
      <pre tabIndex={0} aria-label="Recorded Python program"><code>{rescue.program}</code></pre>
      <details>
        <summary>Show the verified trace</summary>
        <p>At odd indices, Python skips <code>mark(x)</code>. The marks occur in this order: <code>[2, 0, 5, 1, -1, 1, 4, 2, 3]</code>. The total is 7, the sum at even positions is 13, and there are 9 marks. The program prints <code>7 + 13 − 2 × 9 = 2</code>.</p>
      </details>
    </div>
    <div className="replay-result">
      <div className="replay-label">Recorded answer</div>
      <div role="group" aria-label="Replay depth" className="replay-controls">
        {rescue.passes.map(row => <button key={row.requested_depth} type="button" aria-pressed={row.requested_depth === pass} onClick={() => setPass(row.requested_depth)}>
          {row.requested_depth} {row.requested_depth === 1 ? 'pass' : 'passes'}
        </button>)}
      </div>
      <div className="replay-response" aria-live="polite">
        <strong>{answer.prediction}</strong>
        <span className={answer.correct ? 'answer-correct' : 'answer-wrong'}>{answer.correct ? 'Completed · correct' : 'Completed · wrong integer'}</span>
        <dl>
          <div><dt>Verified answer</dt><dd>{rescue.target}</dd></div>
          <div><dt>Generated tokens</dt><dd>{answer.generated_tokens} / {integer.format(answer.cap)}</dd></div>
        </dl>
      </div>
      <p>Each button shows a separate recorded request on the same prompt. The frozen routers chose two passes on this case.</p>
    </div>
  </div>
}

const tools = [
  { href: 'benchmarks', title: 'Depth & compute', copy: 'Compare shared and untied models across benchmarks, splits, seeds, and passes.' },
  { href: 'cases', title: 'Case explorer', copy: 'Inspect the inputs, targets, and per-pass predictions for individual examples.' },
  { href: 'activations', title: 'Hidden states', copy: 'Follow recorded query representations across recurrent passes in a shared PCA projection.' },
  { href: 'policies', title: 'Depth policies', copy: 'Compare fixed budgets with the synthetic benchmark validation rule.' },
]

const reports = [
  [policyReport, 'Completed errors & frozen routing', 'Final Inkling study'],
  ['research-showcase', 'LoopLab research summary', 'Project write-up'],
  ['phase2-benchmarks', 'Controlled synthetic benchmarks', 'Dataset and results'],
  ['inkling-feasibility', 'Quantized checkpoint & answer protocol', 'Integration'],
  ['inkling-native-depth', 'Native request-local depth', 'Runtime validation'],
  ['inkling-phase4', 'Budget controls & easy tasks', 'Pilot'],
  ['inkling-coding-depth', 'Harder function writing & retries', 'Pilot'],
  ['inkling-learned-controller', 'Learned depth and token caps', 'Controller'],
  ['inkling-mixed-depth', 'Cycle and weighted-graph routing', 'Controller'],
  ['research-plan', 'Experimental design', 'Methods'],
  ['showcase-verification', 'Build and test report', 'Local verification'],
]

export function Research({ section }: { section: string }) {
  useEffect(() => {
    if (section !== 'overview') document.getElementById(section)?.scrollIntoView()
  }, [section])

  return <div className="research-page">
    <a className="skip-link" href="#research-main" onClick={event => {
      event.preventDefault()
      document.getElementById('research-main')?.focus()
    }}>Skip to content</a>
    <header className="research-header research-width">
      <ResearchBrand />
      <nav aria-label="Showcase sections"><a href="#findings">Findings</a><a href="#methods">Methods</a><a href="#sources">Reports</a></nav>
      <a className="lab-link" href="#benchmarks">Open LoopScope</a>
    </header>
    <main id="research-main" className="research-width" tabIndex={-1}>
      <section className="research-hero" aria-labelledby="research-title">
        <div className="hero-story">
          <p className="research-kicker"><span className="kicker-line" /> Adaptive transformer depth</p>
          <h1 id="research-title">How much does<br className="hero-break" /> <em>another pass</em> buy?</h1>
          <p>LoopLab tests when reusing transformer weights improves an answer, and whether a request can be routed to the right depth before generation.</p>
          <div className="research-actions"><a className="research-primary" href="#findings">Explore the findings</a><a className="research-link" href="#replay">Replay a real case</a></div>
        </div>
        <LoopDiagram />
      </section>

      <dl className="research-stats" aria-label="Study highlights">
        <div><dt>{study.prompts}</dt><dd>distinct prompts across four stages</dd></div>
        <div><dt>{study.requests}</dt><dd>native requests in the final study</dd></div>
        <div><dt>{study.rescues}</dt><dd>finished one-pass errors fixed at depth three</dd></div>
        <div><dt>{percent(study.routerSavings)}</dt><dd>less estimated work than fixed two, with the same 15 solves</dd></div>
      </dl>

      <section className="research-section" id="findings" aria-labelledby="findings-title">
        <div className="section-lead"><div><p className="research-kicker">Held-out Inkling study</p><h2 id="findings-title">What extra depth buys</h2></div>
        <p>On {study.heldOut} fresh prompts, one, two, and three passes solved {study.fixed[0].solved}, {study.fixed[1].solved}, and {study.fixed[2].solved}. All {study.completed} requests finished with parseable integers under the same {integer.format(study.cap)}-token generation cap.</p></div>
        <PolicyChart />
        <div className="finding-notes">
          <article><h3>What the routers saved</h3><p>Both frozen routers matched the same 15 solves as fixed two with {percent(study.routerSavings)} less estimated work. Fixed three solved the remaining case, so the routers missed the strict target of matching the strongest fixed setting.</p></article>
          <article><h3>What hindsight could save</h3><p>The hindsight oracle solved all 16 with {percent(study.oracleSavings)} less estimated work than fixed three. Its choices use the verified answers and measure a retrospective bound within this depth grid.</p></article>
        </div>
        <p className="source-line">Estimated work is <code>(12 + 12 × passes) × (prompt tokens + generated tokens)</code>. It counts layer-token operations. Native request time is measured separately on the study machine.</p>
        <div className="source-line source-links"><Source name={policyReport}>Completed-depth report</Source><a className="research-link" href={artifact('inkling-completed-depth-evaluation.json')}>Policy analysis JSON</a></div>
      </section>

      <section className="research-section" id="replay" aria-labelledby="replay-title">
        <div className="section-lead"><div><p className="research-kicker">Measured answer replay</p><h2 id="replay-title">A completed error, corrected</h2></div>
        <p>Python’s short-circuit rules change which calls to <code>mark</code> run and which values are saved. Step through the returned integers at each depth.</p></div>
        <CaseReplay />
        <p className="source-line"><a className="research-link" href={artifact(testArtifact)}>Held-out request records</a></p>
      </section>

      <section className="research-section" id="methods" aria-labelledby="methods-title">
        <div className="section-lead"><div><p className="research-kicker">From small models to native requests</p><h2 id="methods-title">How the study evolved</h2></div>
        <p>Controlled classifiers isolated weight sharing. The Inkling studies then tested depth on generated answers, where the token cap can change what an accuracy comparison measures.</p></div>
        <div className="method-story">
          <article><h3>Share the weights, vary the depth</h3><p>LoopLab’s shared model calls one attention and feed-forward block repeatedly on the updated hidden state. Its untied baselines use independent layer weights, matched by stored parameters, effective depth, or estimated training compute. Four synthetic tasks vary hops, graph distance, arithmetic operations, and selection rank. The benchmark design separates harder queries from longer inputs.</p><Source name="phase2-benchmarks">Synthetic benchmark protocol</Source></article>
          <article><h3>Deeper sometimes hurt</h3><p>The first shared classifier scored 0/512 on longer-hop graphs at both three and four passes. Across three seeds, in-range arithmetic improved from 45.9% to 50.8% from one to four passes, while harder sequence selection fell from 46.2% to 41.4%. Both graph models trailed their in-range one-edge shortcuts. These controls exposed where extra depth failed to improve generalization.</p><a className="research-link" href={artifact('phase1-m5-pilot.json')}>Initial graph measurements</a></article>
          <article><h3>Load the research checkpoint once</h3><p>The 24 GB Apple M5 ran a 17.6 GB IQ4_NL GGUF of the separate <code>TML-d24-varloop-research</code> checkpoint. Standard Inkling 2 Mini runs the shared middle stack three times. The patched llama.cpp runtime shares loaded weights and creates a fresh request context with its own fixed depth and cache. Eight valid switched requests matched fixed-depth references across 192 token positions, including full-logit fingerprints.</p><Source name="inkling-native-depth">Native depth validation</Source></article>
          <article><h3>Separate caps from wrong answers</h3><p>An early one-letter protocol sometimes left thinking without a visible answer. After correction, extra depth helped longer graphs finish within 192 tokens. At 320 tokens, one pass solved all 12 held-out cycles in a later sweep. Weighted paths hit the cap at every depth, and all five one-pass hard coding submissions capped out at 2,048. Retrying those already expensive attempts cost more than fixed three for the same two coding solves.</p><div className="source-links"><Source name="inkling-feasibility">Answer protocol</Source><Source name="inkling-mixed-depth">Cycle and weighted tasks</Source><Source name="inkling-coding-depth">Hard coding</Source></div></article>
        </div>
        <div className="controller-story">
          <div><p className="research-kicker">Adaptive controller</p><h3>Route before generating</h3><p>The final study chose short Python tasks so the experiment could count wrong completed answers separately from cap stops. All eight held-out folds worked at every depth. On short-circuit traces, {study.family.short_circuit['1'].correct}, {study.family.short_circuit['2'].correct}, and {study.family.short_circuit['3'].correct} of eight worked at one, two, and three passes.</p><p>A regression router estimated success and work from task family and length category. A family lookup traded training solve rate against work. Both were frozen after calibration and selected a single depth before each request. The test measures new inputs within two known templates on one checkpoint.</p><Source name={policyReport}>Full protocol and limitations</Source></div>
          <ol className="study-flow" aria-label="Study stages">{studySplits.map(split => <li key={split.name}><div><strong>{split.name}</strong><span>{split.purpose}</span></div><b>{split.prompts}<small> prompts</small></b></li>)}</ol>
        </div>
      </section>

      <section className="research-section tools-section" id="tools" aria-labelledby="tools-title">
        <div className="section-lead"><div><p className="research-kicker">LoopScope</p><h2 id="tools-title">Explore the raw benchmarks</h2></div>
        <p>Revisit the measured Phase 2 classifiers with the original dashboard tools. The browser reads a prerecorded snapshot.</p></div>
        <div className="research-tools">{tools.map(tool => <a key={tool.href} href={`#${tool.href}`}><h3>{tool.title}</h3><p>{tool.copy}</p></a>)}</div>
      </section>

      <section className="research-section sources-section" id="sources" aria-labelledby="sources-title">
        <div className="section-lead"><div><p className="research-kicker">Evidence archive</p><h2 id="sources-title">Research reports</h2></div>
        <p>Read the protocols, measured outcomes, and limitations. The reports link to the saved measurements.</p></div>
        <ul className="research-reports">{reports.map(([path, title, kind]) => <li key={path}><a href={report(path)}><span>{title}</span><small>{kind}</small></a></li>)}</ul>
      </section>
    </main>
    <footer className="research-footer research-width"><ResearchBrand /><a className="research-link" href="#methodology">LoopScope data & methods</a></footer>
  </div>
}
