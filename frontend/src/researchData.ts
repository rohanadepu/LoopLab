import evaluation from '../../results/inkling-completed-depth-evaluation.json'
import frozen from '../../results/inkling-completed-depth-frozen.json'
import pilot from '../../results/inkling-completed-depth-pilot.json'
import extension from '../../results/inkling-completed-depth-pilot-extension.json'
import training from '../../results/inkling-completed-depth-training.json'
import test from '../../results/inkling-completed-depth-test.json'

export const report = (name: string) => `${import.meta.env.BASE_URL}docs/${name}.html`
export const artifact = (name: string) => `${import.meta.env.BASE_URL}results/${name}`

export const studySplits = [
  { name: 'Pilot', prompts: new Set([...pilot.answers, ...extension.answers].map(row => row.id)).size, purpose: 'Screen task families' },
  { name: 'Training', prompts: new Set(training.answers.filter(row => row.id.startsWith('train-')).map(row => row.id)).size, purpose: 'Fit routing rules' },
  { name: 'Calibration', prompts: new Set(training.answers.filter(row => row.id.startsWith('validation-')).map(row => row.id)).size, purpose: 'Select and freeze policies' },
  { name: 'Held-out test', prompts: evaluation.n, purpose: 'Compare frozen choices' },
]

export const study = {
  prompts: studySplits.reduce((total, split) => total + split.prompts, 0),
  requests: pilot.answers.length + extension.answers.length + training.answers.length + test.answers.length,
  heldOut: evaluation.n,
  completed: test.answers.filter(row => row.eos && row.visible_status === 'parsed').length,
  cap: frozen.calibration_fixed.action[1],
  rescues: evaluation.deeper_rescues.length,
  routerSavings: evaluation.policies.regression.against_calibration_fixed.work_savings,
  oracleSavings: evaluation.oracle.work_savings_at_fixed_accuracy,
  fixed: evaluation.fixed,
  family: evaluation.by_family,
}

export const policies = [
  ...evaluation.fixed.map(({ action, solved, mean_work, mean_native_seconds }) => ({
    id: `fixed-${action[0]}`,
    label: `Fixed ${action[0]}`,
    solved, work: mean_work, seconds: mean_native_seconds,
    kind: 'fixed' as const,
    description: `Uses ${action[0]} ${action[0] === 1 ? 'pass' : 'passes'} for every request.`,
  })),
  {
    id: 'router', label: 'Frozen routers',
    solved: evaluation.policies.regression.solved, work: evaluation.policies.regression.mean_work,
    seconds: evaluation.policies.regression.mean_native_seconds, kind: 'router' as const,
    description: 'Regression and family lookup chose the same depth for every test prompt. Both used one pass for folds and two for short-circuit traces.',
  },
  {
    id: 'oracle', label: 'Hindsight oracle',
    solved: evaluation.oracle.max_solves, work: evaluation.oracle.min_mean_work_at_fixed_accuracy,
    seconds: null, kind: 'oracle' as const,
    description: 'Uses the verified answers to choose the cheapest correct depth for each prompt. This is a retrospective bound within the measured depths.',
  },
]

const example = evaluation.deeper_rescues.find(row => row.id === 'test-short_circuit-04')!
export const rescue = {
  id: example.id,
  target: example.target,
  // Prompt reproduced by completed_tasks.dataset('test', ('fold', 'short_circuit'), 8).
  program: `seen = []
def mark(x):
    seen.append(x)
    return x % 3 == 0
total = 0
for i, x in enumerate([2, 7, 1, 3, 4, 5]):
    if (i % 2 == 0 and mark(x)) or mark(x - 2):
        total += x
print(total + sum(seen[::2]) - 2 * len(seen))`,
  passes: test.answers.filter(row => row.id === example.id)
    .sort((a, b) => a.requested_depth - b.requested_depth),
}
