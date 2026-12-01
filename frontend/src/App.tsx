import { lazy, Suspense, useEffect, useState } from 'react'
import { Research } from './Research'

const Dashboard = lazy(() => import('./Dashboard'))
const VIEWS = ['benchmarks', 'cases', 'activations', 'policies', 'methodology'] as const
type View = typeof VIEWS[number]
const RESEARCH_SECTIONS = ['overview', 'findings', 'replay', 'methods', 'tools', 'sources', 'research-main'] as const
type ResearchSection = typeof RESEARCH_SECTIONS[number]

function locationFromHash(): View | ResearchSection {
  const hash = window.location.hash.slice(1)
  return VIEWS.find(view => view === hash)
    ?? RESEARCH_SECTIONS.find(section => section === hash)
    ?? 'overview'
}

export default function App() {
  const [location, setLocation] = useState(locationFromHash)
  useEffect(() => {
    const change = () => {
      const next = locationFromHash()
      setLocation(next)
      if (next === 'overview' || VIEWS.some(view => view === next)) window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  const explorer = VIEWS.find(view => view === location)
  return explorer ? <Suspense fallback={<p className="route-loading" role="status">Loading LoopScope…</p>}><Dashboard view={explorer} /></Suspense> : <Research section={location} />
}

