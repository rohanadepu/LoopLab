import { ChevronDown, CircleAlert, LoaderCircle } from 'lucide-react'
import type { ReactNode } from 'react'

export function SelectField({ label, value, options, onChange }: {
  label: string
  value: string
  options: { value: string; label: string }[]
  onChange: (value: string) => void
}) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <span className="select-wrap">
        <select value={value} onChange={event => onChange(event.currentTarget.value)}>
          {options.map(option => <option value={option.value} key={option.value}>{option.label}</option>)}
        </select>
        <ChevronDown size={15} aria-hidden="true" />
      </span>
    </label>
  )
}

export function PassPicker({ depths, active, onChange }: { depths: number[]; active: number; onChange: (depth: number) => void }) {
  return (
    <div className="pass-control">
      <span className="field-label">Focus pass</span>
      <div className="segmented" role="group" aria-label="Focus pass">
        {depths.map(depth => <button type="button" key={depth} aria-pressed={depth === active} onClick={() => onChange(depth)}>{depth}</button>)}
      </div>
    </div>
  )
}

export function Panel({ title, description, extra, className = '', children }: {
  title: string
  description?: string
  extra?: ReactNode
  className?: string
  children: ReactNode
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-head">
        <div><h2>{title}</h2>{description && <p>{description}</p>}</div>
        {extra}
      </div>
      {children}
    </section>
  )
}

export function Feedback({ error, label }: { error?: string; label: string }) {
  const Icon = error ? CircleAlert : LoaderCircle
  return <div role={error ? 'alert' : 'status'} className="feedback"><Icon size={20} className={error ? '' : 'spin'} />{error ?? label}</div>
}
