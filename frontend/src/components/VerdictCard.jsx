import React from 'react'
import { CheckCircle2, AlertOctagon, HelpCircle } from 'lucide-react'
import { getVerdictData } from '../lib/verdict'
import ConfidenceMeter from './ConfidenceMeter'

export default function VerdictCard({ result }) {
  if (!result) return null

  const v = getVerdictData(result.fake_probability, result.verdict)
  const VerdictIcon = v.type === 'fake' ? AlertOctagon : v.type === 'uncertain' ? HelpCircle : CheckCircle2

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel text-chalk">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 pb-5 border-b border-chalk/15">
        <div className="flex items-center gap-3">
          <div className={`w-10 h-10 rounded-lg flex items-center justify-center shrink-0 ${v.bgColor} border ${v.borderColor}`}>
            <VerdictIcon className="w-5 h-5 stroke-[2]" />
          </div>

          <div>
            <div className="flex items-center gap-2">
              <span className={`text-lg sm:text-xl font-bold tracking-tight ${v.type === 'fake' ? 'text-chalk' : v.textColor}`}>
                {v.label}
              </span>
              <span className={`text-[11px] font-mono px-2 py-0.5 rounded border ${v.confidenceColor}`}>
                {v.confidenceTier} confidence
              </span>
            </div>
            <p className="text-xs text-chalk/60 mt-0.5 font-mono">
              Report ID: {result.report_id?.slice(0, 8) || 'Scan'} · {result.model_name || 'Vision Transformer'}
            </p>
          </div>
        </div>

        <div className="sm:text-right">
          <div className="text-2xl sm:text-3xl font-bold text-chalk tracking-tight tabular-nums">
            {v.percent}%
          </div>
          <div className="text-[11px] font-mono text-chalk/60 uppercase tracking-wider">
            Synthetic probability
          </div>
        </div>
      </div>

      <div className="pt-5 space-y-2.5">
        <ConfidenceMeter percent={v.percent} barColor={v.barColor} />
        <p className="text-xs text-chalk/80 leading-relaxed pt-1 font-mono">
          {v.explanation}
        </p>
      </div>
    </div>
  )
}
