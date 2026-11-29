import React from 'react'
import { User, Users } from 'lucide-react'
import { getVerdictData } from '../lib/verdict'

export default function FacesGrid({ faces = [], faceDetected = true }) {
  if (!faceDetected || faces.length === 0) {
    return (
      <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 shadow-panel text-chalk">
        <div className="flex items-center gap-2 mb-1.5">
          <User className="w-4 h-4 text-violet stroke-[2]" />
          <h3 className="font-heading font-bold text-sm text-chalk">
            Faces localized
          </h3>
        </div>
        <p className="text-xs font-mono text-chalk/70">
          No distinct human face detected. Full image analyzed.
        </p>
      </div>
    )
  }

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel text-chalk">
      <div className="flex items-center justify-between pb-3 border-b border-chalk/15 mb-3.5">
        <div className="flex items-center gap-2">
          <Users className="w-4 h-4 text-violet stroke-[2]" />
          <div>
            <h3 className="font-heading font-bold text-sm sm:text-base text-chalk">
              Faces localized ({faces.length})
            </h3>
            <p className="text-xs font-mono text-chalk/70">
              MTCNN cropped regions with +20% contextual boundary margin.
            </p>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
        {faces.map((f, idx) => {
          const v = getVerdictData(f.fake_probability)
          const bboxStr = f.bbox ? `[${f.bbox.join(', ')}]` : 'N/A'

          return (
            <div
              key={idx}
              className="p-3 rounded-lg bg-chalk/5 border border-chalk/10 flex items-center justify-between gap-3"
            >
              <div>
                <div className="text-xs font-mono font-bold text-chalk">Face #{idx + 1}</div>
                <div className="text-[11px] font-mono text-chalk/60 mt-0.5">
                  BBox: {bboxStr}
                </div>
              </div>

              <div className="text-right">
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono border ${v.bgColor} ${v.textColor} ${v.borderColor}`}
                >
                  {v.percent}% {v.label}
                </span>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
