import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts'
import { mflops, pct } from './data'
import type { DepthMetric, Point } from './data'

const AXIS = '#737287'
const GRID = '#eeedf3'
const PRIMARY = '#275846'
const COMPARE = '#a14930'
const TOOLTIP = { borderRadius: 12, border: '1px solid #e5e1f2', boxShadow: '0 8px 28px #25204a16', fontSize: 13 }

function accuracyDomain(values: number[]): [number, number] {
  if (!values.length) return [0, 1]
  return [
    Math.max(0, Math.floor((Math.min(...values) - .035) * 10) / 10),
    Math.min(1, Math.ceil((Math.max(...values) + .035) * 10) / 10),
  ]
}

export function AccuracyChart({ metrics, comparison, active, control, selectedLabel, comparisonLabel }: {
  metrics: DepthMetric[]; comparison: DepthMetric[]; active: number; control?: number
  selectedLabel: string; comparisonLabel: string
}) {
  const rows = [...new Set([...metrics, ...comparison].map(point => point.depth))].sort((a, b) => a - b)
    .map(depth => ({ depth, selected: metrics.find(point => point.depth === depth)?.accuracy,
      compare: comparison.find(point => point.depth === depth)?.accuracy }))
  const values = [...metrics, ...comparison].map(point => point.accuracy)
  if (control !== undefined) values.push(control)
  const [low, high] = accuracyDomain(values)
  const xDomain = rows.length === 1 ? [rows[0].depth - 1, rows[0].depth + 1] : ['dataMin', 'dataMax']
  return <div className="chart" aria-label="Accuracy by block application" role="img">
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <ComposedChart data={rows} margin={{ left: 1, right: 16, top: 12, bottom: 14 }}>
        <defs><linearGradient id="accuracy-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor={PRIMARY} stopOpacity={.20} /><stop offset="100%" stopColor={PRIMARY} stopOpacity={.015} /></linearGradient></defs>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis dataKey="depth" type="number" domain={xDomain} ticks={rows.map(row => row.depth)}
          tick={{ fontSize: 12, fill: AXIS }} axisLine={false} tickLine={false} tickMargin={9} />
        <YAxis domain={[low, high]} tickFormatter={value => `${Math.round(value * 100)}%`} width={46}
          tick={{ fontSize: 12, fill: AXIS }} axisLine={false} tickLine={false} />
        <Tooltip formatter={(value) => pct(Number(value))} labelFormatter={value => `Pass ${value}`}
          contentStyle={TOOLTIP} cursor={{ stroke: '#c7b9f7', strokeDasharray: '3 4' }} />
        <ReferenceLine x={active} stroke="#a789f0" strokeDasharray="4 5" />
        {control !== undefined && <ReferenceLine y={control} stroke="#a09aac" strokeDasharray="4 5" />}
        <Area name={selectedLabel} type="linear" dataKey="selected" stroke={PRIMARY} strokeWidth={2.5} fill="url(#accuracy-fill)" baseValue={low}
          dot={{ r: 4, fill: '#fff', stroke: PRIMARY, strokeWidth: 2 }} activeDot={{ r: 6 }} isAnimationActive={false} />
        {comparison.length > 0 && <Line name={comparisonLabel} dataKey="compare" stroke={COMPARE} strokeWidth={2} strokeDasharray="5 4"
          dot={{ r: 5, fill: '#fff', stroke: COMPARE, strokeWidth: 2 }} isAnimationActive={false} />}
      </ComposedChart>
    </ResponsiveContainer>
  </div>
}

interface Coordinate { x: number; y: number; label: string; depth?: number }
interface Series { name: string; color: string; points: Coordinate[] }

export function ComputeChart({ series, selected, description = 'Accuracy versus estimated forward work' }: {
  series: Series[]; selected?: Coordinate; description?: string
}) {
  const domain = accuracyDomain(series.flatMap(item => item.points.map(point => point.y)))
  return <div className="chart chart-compute" aria-label={description} role="img">
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <ScatterChart margin={{ left: 1, right: 19, top: 12, bottom: 14 }}>
        <CartesianGrid vertical={false} stroke={GRID} />
        <XAxis type="number" dataKey="x" name="Forward work" domain={['auto', 'auto']} tickFormatter={value => `${Number(value).toFixed(1)}`}
          tick={{ fontSize: 12, fill: AXIS }} axisLine={false} tickLine={false} tickMargin={9} />
        <YAxis type="number" dataKey="y" name="Accuracy" domain={domain} allowDataOverflow
          tickFormatter={value => pct(Number(value)).replace('.0%', '%')}
          tick={{ fontSize: 12, fill: AXIS }} width={48} axisLine={false} tickLine={false} />
        <Tooltip cursor={{ strokeDasharray: '3 4' }} content={({ active, payload }) => {
          const point = payload?.[0]?.payload as Coordinate | undefined
          if (!active || !point) return null
          return <div className="chart-tooltip"><strong>{point.label}</strong><span>{pct(point.y)} exact match</span><span>{mflops(point.x * 1_000_000)}</span></div>
        }} />
        {series.map(item => <Scatter key={item.name} name={item.name} data={item.points} fill={item.color}
          line={item.points.length > 1 ? { stroke: item.color, strokeWidth: 1.5, strokeDasharray: '4 4' } : false}
          isAnimationActive={false} />)}
        {selected && <Scatter name="Focused pass" data={[selected]} fill={PRIMARY} stroke="#fff" strokeWidth={2.5} isAnimationActive={false} />}
      </ScatterChart>
    </ResponsiveContainer>
  </div>
}

export function ProjectionChart({ points, chosen, colors, axisLabels }: {
  points: Point[]; chosen: Point[]; colors: Record<number, string>; axisLabels: [string, string]
}) {
  const depths = [...new Set(points.map(point => point.application))].sort((a, b) => a - b)
  return <div className="chart projection-chart" aria-label="PCA projection of query activations" role="img">
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <ScatterChart margin={{ left: 10, right: 24, top: 18, bottom: 32 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="3 4" />
        <XAxis dataKey="x" type="number" name="PC1" domain={['auto','auto']}
          tick={{ fontSize: 12, fill: AXIS }} tickLine={false} axisLine={false}
          label={{ value: axisLabels[0], position: 'insideBottom', offset: -19, fill: AXIS, fontSize: 13 }} />
        <YAxis dataKey="y" type="number" name="PC2" domain={['auto','auto']} width={55}
          tick={{ fontSize: 12, fill: AXIS }} tickLine={false} axisLine={false}
          label={{ value: axisLabels[1], angle: -90, position: 'insideLeft', fill: AXIS, fontSize: 13 }} />
        <Tooltip cursor={false} content={({ active, payload }) => {
          const point = payload?.[0]?.payload as Point | undefined
          if (!active || !point) return null
          return <div className="chart-tooltip"><strong>Pass {point.application}</strong><span>{point.sample_id.slice(0, 8)} · seed {point.seed}</span><span>PC1 {point.x.toFixed(2)} · PC2 {point.y.toFixed(2)}</span></div>
        }} />
        {depths.map(depth => <Scatter key={depth} name={`Pass ${depth}`}
          data={points.filter(point => point.application === depth)} fill={colors[depth] ?? PRIMARY}
          fillOpacity={chosen.length ? .30 : .78} isAnimationActive={false} />)}
        {chosen.length > 0 && <Scatter name="Selected trajectory" data={chosen} fill="#251544"
          line={{ stroke: '#251544', strokeWidth: 2 }} stroke="#fff" strokeWidth={1.5} isAnimationActive={false} />}
      </ScatterChart>
    </ResponsiveContainer>
  </div>
}
