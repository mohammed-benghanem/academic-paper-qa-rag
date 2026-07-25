interface ConfidenceBarProps {
  value: number
}

function labelFor(value: number): { label: string; barClass: string; textClass: string } {
  if (value >= 0.66)
    return { label: 'High', barClass: 'bg-emerald-500', textClass: 'text-emerald-600 dark:text-emerald-400' }
  if (value >= 0.33)
    return { label: 'Medium', barClass: 'bg-amber-500', textClass: 'text-amber-600 dark:text-amber-400' }
  return { label: 'Low', barClass: 'bg-rose-500', textClass: 'text-rose-600 dark:text-rose-400' }
}

export function ConfidenceBar({ value }: ConfidenceBarProps) {
  const percent = Math.round(Math.min(1, Math.max(0, value)) * 100)
  const { label, barClass, textClass } = labelFor(value)

  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-xs font-medium">
        <span className="text-slate-500 dark:text-slate-400">Confidence</span>
        <span className={textClass}>
          {label} · {percent}%
        </span>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
        <div
          className={`h-full rounded-full transition-all duration-500 ${barClass}`}
          style={{ width: `${percent}%` }}
          role="progressbar"
          aria-valuenow={percent}
          aria-valuemin={0}
          aria-valuemax={100}
        />
      </div>
    </div>
  )
}
