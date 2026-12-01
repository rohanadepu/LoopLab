import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { depthMetrics, median, shortcutMetrics } from './data'
import type { BenchmarkData, Scope } from './data'

const raw = readFileSync(new URL('../public/data/benchmarks/arithmetic_chain.json', import.meta.url), 'utf8')
const data: BenchmarkData = JSON.parse(raw)
const scope: Scope = { benchmark: 'arithmetic_chain', split: 'test_id', model: 'looped', seed: null }

describe('recorded metrics', () => {
  it('aggregates measured counts across the selected seeds', () => {
    const metrics = depthMetrics(data, scope, 1)
    expect(metrics.map(point => point.depth)).toEqual([1, 2, 3, 4, 6])
    expect(metrics[3]).toMatchObject({ correct: 585, count: 1152, flops: 1551840 })
    expect(metrics[3].accuracy).toBeCloseTo(585 / 1152)
  })
  it('uses the longer profiling inputs for the length split and filters training seed', () => {
    const metrics = depthMetrics(data, { ...scope, split: 'test_length', seed: 42 }, 32)
    expect(metrics.every(point => point.count === 384)).toBe(true)
    expect(metrics[3].flops).toBe(2215392)
    expect(metrics[3].milliseconds).toBeGreaterThan(0)
  })
  it('keeps shortcuts scoped to their recorded split', () => {
    const first = shortcutMetrics(data, 'test_id').find(row => row.key === 'first_operation')
    const longer = shortcutMetrics(data, 'test_length').find(row => row.key === 'first_operation')
    expect(first?.accuracy).toBeCloseTo(.448)
    expect(longer?.accuracy).toBeCloseTo(.477)
  })
  it('does not mutate the timings supplied to the median', () => {
    const values = [5, 3, 1, 2]
    expect(median(values)).toBe(2.5)
    expect(values).toEqual([5, 3, 1, 2])
    expect(median([])).toBeNull()
  })
})
