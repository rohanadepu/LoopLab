import { useEffect, useState } from 'react'

export const BENCHMARKS: Record<string, { name: string; unit: string; note: string }> = {
  arithmetic_chain: { name: 'Arithmetic chains', unit: 'operations', note: 'Apply the requested prefix of modular additions and multiplications.' },
  cycle_traversal: { name: 'Cycle traversal', unit: 'hops', note: 'Follow shuffled directed edges for the requested number of hops.' },
  graph_reachability: { name: 'Graph reachability', unit: 'steps', note: 'Decide whether the queried nodes share a directed component.' },
  sequence_selection: { name: 'Sequence selection', unit: 'rank', note: 'Find the requested order statistic, counting duplicate values.' },
}

export const SPLITS: Record<string, string> = {
  test_id: 'In range',
  test_difficulty: 'Harder queries',
  test_length: 'Longer inputs',
  validation: 'Validation',
}
export const MODELS: Record<string, string> = {
  looped: 'Variable-depth shared',
  looped_fixed_train: 'Fixed-depth shared',
  untied_param_match: 'Parameter-matched untied',
  untied_depth_match: 'Depth-matched untied',
  untied_train_compute_match: 'Compute-matched untied',
}
export const SHORTCUTS: Record<string, string> = {
  one_edge: 'Follow one edge',
  direct_edge: 'Check direct edge',
  first_operation: 'Apply first operation',
  minimum_value: 'Select minimum',
  train_majority: 'Training majority',
}
export const PASS_COLORS: Record<number, string> = {
  1: '#7b53de', 2: '#157a94', 3: '#bc5b11', 4: '#c34774', 6: '#465eb9',
}

export interface Manifest {
  schema_version: number
  provenance: string
  created_at_utc: string
  environment: { device: string; torch: string; platform: string }
  benchmarks: string[]
  splits: string[]
  seeds: number[]
  models: string[]
  profile_batch_sizes: number[]
  eval_depths: number[]
  tables: Record<string, number>
  checkpoint_count: number
}

interface Accuracy {
  model: string
  seed: number
  split: string
  applications: number
  difficulty: number
  correct: number
  count: number
}

interface Profile {
  model: string
  seed: number
  split: string
  applications: number
  batch_size: number
  median_ms: number
  p95_ms: number
  forward_flops_per_example_estimate: number
  mps_live_tensor_bytes_after: number | null
  mps_driver_bytes_after: number | null
  cuda_peak_allocated_bytes: number | null
}

interface Shortcut {
  baseline: string
  split: string
  difficulty: number
  correct: number
  count: number
}

export interface Comparison {
  split: string
  contrast: string
  candidate_applications: number
  reference_applications: number
  difference: number
  ci95_low: number
  ci95_high: number
}

export interface Policy {
  split: string
  seed: number | null
  policy: string
  fixed_depth: number | null
  correct: number
  count: number
  mean_applications: number
  mean_flops: number
  depth_counts: Record<string, number>
}

export interface BenchmarkData {
  accuracy: Accuracy[]
  profiling: Profile[]
  shortcuts: Shortcut[]
  comparisons: Comparison[]
  policies: {
    tolerance: number
    fallback: number
    rule: { difficulty: number; applications: number; validation_accuracy: number; best_validation_accuracy: number; validation_count: number }[]
    results: Policy[]
  }
}

export interface Case {
  sample_id: string
  difficulty: number
  sequence_length: number
  tokens: [number, number][]
  target: number
  shortcut_prediction: number
  predictions: number[]
}

export interface Cases {
  columns: [model: string, seed: number, applications: number][]
  cases: Case[]
}

export interface Point {
  seed: number
  sample_id: string
  application: number
  difficulty: number
  x: number
  y: number
}

export interface Projection {
  explained_variance_ratio: number[]
  points: Point[]
}

export interface Scope {
  benchmark: string
  split: string
  model: string
  seed: number | null
}

export interface DepthMetric {
  depth: number
  correct: number
  count: number
  accuracy: number
  flops: number | null
  milliseconds: number | null
  liveBytes: number | null
  peakBytes: number | null
}

export const number = (value: number) => new Intl.NumberFormat('en-US').format(value)
export const pct = (value: number) => `${(100 * value).toFixed(1)}%`
export const pp = (value: number) => `${value > 0 ? '+' : ''}${(100 * value).toFixed(1)} pp`
export const mflops = (value: number) => `${(value / 1_000_000).toFixed(2)} MFLOPs`

export function median(input: number[]): number | null {
  if (!input.length) return null
  const sorted = [...input].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export function depthMetrics(data: BenchmarkData, scope: Scope, batchSize: number): DepthMetric[] {
  const counts = new Map<number, { correct: number; count: number }>()
  for (const row of data.accuracy) {
    if (row.model !== scope.model || row.split !== scope.split || (scope.seed !== null && row.seed !== scope.seed)) continue
    const total = counts.get(row.applications) ?? { correct: 0, count: 0 }
    total.correct += row.correct
    total.count += row.count
    counts.set(row.applications, total)
  }
  const profileSplit = scope.split === 'test_length' ? 'test_length' : 'test_id'
  return [...counts.entries()].sort(([a], [b]) => a - b).map(([depth, total]) => {
    const prof = data.profiling.filter(row => row.model === scope.model && row.split === profileSplit &&
      row.applications === depth && row.batch_size === batchSize && (scope.seed === null || row.seed === scope.seed))
    return {
      depth, ...total, accuracy: total.correct / total.count,
      flops: prof[0]?.forward_flops_per_example_estimate ?? null,
      milliseconds: median(prof.map(row => row.median_ms)),
      liveBytes: median(prof.flatMap(row => row.mps_live_tensor_bytes_after === null ? [] : [row.mps_live_tensor_bytes_after])),
      peakBytes: median(prof.flatMap(row => row.cuda_peak_allocated_bytes === null ? [] : [row.cuda_peak_allocated_bytes])),
    }
  })
}

export function shortcutMetrics(data: BenchmarkData, split: string) {
  const counts = new Map<string, { correct: number; count: number }>()
  for (const row of data.shortcuts.filter(row => row.split === split)) {
    const total = counts.get(row.baseline) ?? { correct: 0, count: 0 }
    total.correct += row.correct
    total.count += row.count
    counts.set(row.baseline, total)
  }
  return [...counts.entries()].map(([key, stats]) => ({ key, name: SHORTCUTS[key] ?? key, accuracy: stats.correct / stats.count }))
}

export const dataUrl = (path: string) => `${(import.meta.env.VITE_DATA_BASE ?? `${import.meta.env.BASE_URL}data`).replace(/\/$/, '')}/${path}`

const requestCache = new Map<string, Promise<unknown>>()

function readJson<T>(path: string): Promise<T> {
  let request = requestCache.get(path)
  if (!request) {
    request = fetch(dataUrl(path)).then(response => {
      if (!response.ok) throw new Error(`Could not load ${path} (${response.status}).`)
      return response.json()
    }).catch((error: unknown) => {
      requestCache.delete(path)
      throw error
    })
    requestCache.set(path, request)
  }
  return request as Promise<T>
}

export function useResource<T>(path: string | null) {
  const [state, setState] = useState<{ path: string; data?: T; error?: string }>()
  useEffect(() => {
    if (!path) return
    let active = true
    readJson<T>(path).then(
      data => { if (active) setState({ path, data }) },
      (error: unknown) => { if (active) setState({ path, error: error instanceof Error ? error.message : 'Could not load data.' }) },
    )
    return () => { active = false }
  }, [path])
  return state?.path === path ? state : undefined
}
