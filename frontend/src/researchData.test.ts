import { describe, expect, it } from 'vitest'
import { policies, rescue, study, studySplits } from './researchData'

describe('completed-depth showcase evidence', () => {
  it('keeps the headline counts and policy work aligned with the recorded study', () => {
    expect(studySplits.map(split => split.prompts)).toEqual([16, 8, 8, 16])
    expect([study.prompts, study.requests, study.completed, study.cap, study.rescues]).toEqual([48, 144, 48, 2048, 6])
    expect(policies.map(({ solved, work }) => [solved, work])).toEqual([
      [10, 15093], [15, 22315.5], [16, 30873], [15, 20690.25], [16, 20268.75],
    ])
    expect(study.routerSavings).toBeCloseTo(1 - 20690.25 / 22315.5, 6)
    expect(study.oracleSavings).toBeCloseTo(1 - 20268.75 / 30873, 6)
  })

  it('replays three finished requests on the same short-circuit prompt and cap', () => {
    expect(rescue.target).toBe(2)
    expect(rescue.passes.map(row => [row.requested_depth, row.prediction, row.generated_tokens, row.eos, row.cap]))
      .toEqual([[1, 3, 789, true, 2048], [2, 5, 892, true, 2048], [3, 2, 890, true, 2048]])
  })
})
