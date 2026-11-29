import React from 'react'

export default function ConfidenceMeter({ percent, barColor = 'bg-violet' }) {
  const clamped = Math.max(0, Math.min(100, Number(percent) || 0))

  return (
    <div className="w-full space-y-2">
      <div className="relative h-2.5 w-full bg-chalk/15 rounded border border-chalk/20 overflow-hidden">
        <div
          className={`h-full transition-all duration-500 ease-out ${barColor}`}
          style={{ width: `${clamped}%` }}
        />
        <div
          className="absolute top-0 bottom-0 w-[1px] bg-chalk/60 z-10"
          style={{ left: '50%' }}
          title="Decision threshold (50%)"
        />
      </div>

      <div className="flex justify-between items-center text-[10px] font-mono text-chalk/70 px-0.5">
        <span>0% Authentic</span>
        <span className="text-chalk/90 font-semibold">50% decision threshold</span>
        <span>100% Synthetic</span>
      </div>
    </div>
  )
}
