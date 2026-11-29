import React from 'react'
import { BrainCircuit, Activity } from 'lucide-react'
import { deriveReasons, isFakeVerdict } from '../lib/verdict'

export default function ReasonsList({ result }) {
  if (!result) return null

  const reasons = deriveReasons(result)
  const rationale = result.forensic_rationale
  const regionalInfluence = result.regional_influence || []
  const isFake = isFakeVerdict(result.fake_probability, result.verdict)

  return (
    <div className="space-y-4 text-chalk">
      {/* 1. Primary Model Decision Rationale */}
      <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel">
        <div className="flex items-center gap-2 mb-3">
          <BrainCircuit className="w-4 h-4 text-violet stroke-[2]" />
          <h3 className="font-heading font-bold text-sm sm:text-base text-chalk">
            Forensic Decision Rationale
          </h3>
          <span className="ml-auto text-[11px] font-mono font-medium px-2 py-0.5 rounded bg-chalk/10 border border-chalk/20 text-chalk">
            {isFake ? 'MANIPULATION SIGNATURE' : 'BIOMETRIC INTEGRITY'}
          </span>
        </div>

        {rationale ? (
          <div className={`p-4 rounded-lg border text-xs sm:text-sm leading-relaxed font-mono ${
            isFake
              ? 'bg-chalk/10 border-chalk/30 text-chalk'
              : 'bg-violet/10 border-violet/30 text-chalk'
          }`}>
            <p className="font-normal">
              {rationale}
            </p>
          </div>
        ) : (
          <p className="text-xs text-chalk/70 font-mono leading-relaxed">
            Neural inspection evaluated spatial high-frequency characteristics, lighting consistency, and facial organ boundaries.
          </p>
        )}
      </div>

      {/* 2. Regional Facial Influence Analysis */}
      {regionalInfluence.length > 0 && (
        <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4 pb-3 border-b border-chalk/15">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-violet stroke-[2]" />
              <h3 className="font-heading font-bold text-sm sm:text-base text-chalk">
                Regional Facial Influence Analysis
              </h3>
            </div>
            {/* Color Legend */}
            <div className="flex items-center gap-3 text-[11px] font-mono">
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-chalk inline-block" />
                <span className="text-chalk font-bold">Chalk: High</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-violet inline-block" />
                <span className="text-violet font-bold">Violet: Moderate</span>
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-chalk/40 inline-block" />
                <span className="text-chalk/70">Muted: Low</span>
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {regionalInfluence.map((zone, idx) => {
              const lvl = (zone.influence_level || 'Low').toLowerCase()
              const isHigh = lvl.includes('high') || zone.color?.toLowerCase().includes('red')
              const isMod = lvl.includes('mod') || zone.color?.toLowerCase().includes('yellow')

              let badgeBg = 'bg-chalk/10 text-chalk border-chalk/20'
              let barColor = 'bg-chalk/30'
              let dotColor = 'bg-chalk/30'
              let levelLabel = 'Low Influence'

              if (isHigh) {
                badgeBg = 'bg-chalk text-onyx font-bold border-chalk'
                barColor = 'bg-chalk'
                dotColor = 'bg-chalk'
                levelLabel = 'High Influence'
              } else if (isMod) {
                badgeBg = 'bg-violet/20 text-violet font-semibold border-violet'
                barColor = 'bg-violet'
                dotColor = 'bg-violet'
                levelLabel = 'Moderate Influence'
              }

              return (
                <div
                  key={idx}
                  className="p-3.5 rounded-lg bg-chalk/5 border border-chalk/10 flex flex-col justify-between"
                >
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <span className="text-xs font-heading font-bold text-chalk truncate">
                      {zone.region_name || `Zone ${idx + 1}`}
                    </span>
                    <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${badgeBg}`}>
                      {levelLabel}
                    </span>
                  </div>

                  <p className="text-[11px] font-mono text-chalk/70 mb-2 leading-relaxed">
                    {zone.description || 'Regional activation evaluated across local patches.'}
                  </p>

                  {/* Weight bar */}
                  <div className="flex items-center gap-2 pt-1 font-mono text-[10px] text-chalk/60">
                    <div className="flex-1 h-1.5 rounded bg-chalk/10 overflow-hidden">
                      <div
                        className={`h-full ${barColor}`}
                        style={{ width: `${Math.round((zone.relative_weight || 0.3) * 100)}%` }}
                      />
                    </div>
                    <span>{Math.round((zone.relative_weight || 0.3) * 100)}%</span>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
