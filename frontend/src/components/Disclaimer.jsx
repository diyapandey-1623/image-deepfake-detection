import React from 'react'
import { ShieldAlert } from 'lucide-react'

export default function Disclaimer() {
  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-4 text-xs font-mono text-chalk/70 flex items-start gap-3">
      <ShieldAlert className="w-4 h-4 text-violet shrink-0 mt-0.5 stroke-[2]" />
      <div className="space-y-0.5">
        <h4 className="font-heading font-bold text-chalk text-xs">
          Forensic research advisory
        </h4>
        <p className="leading-relaxed text-[11px] text-chalk/70 font-mono">
          Results are statistical estimates and should assist, not replace, human forensic verification. Extreme compression, blur, or novel generative models may introduce false positives or negatives.
        </p>
      </div>
    </div>
  )
}
