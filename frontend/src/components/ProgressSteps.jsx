import React, { useState, useEffect } from 'react'
import { Check, Loader2, X } from 'lucide-react'

const STEPS = [
  { id: 1, label: 'Face detection & boundary margin extraction' },
  { id: 2, label: 'EXIF metadata & Error Level Analysis (ELA)' },
  { id: 3, label: 'Vision Transformer neural classification' },
  { id: 4, label: 'Generating Grad-CAM forensic visualization' },
]

export default function ProgressSteps({ previewUrl, onCancel }) {
  const [currentStep, setCurrentStep] = useState(1)

  useEffect(() => {
    const t1 = setTimeout(() => setCurrentStep(2), 650)
    const t2 = setTimeout(() => setCurrentStep(3), 1300)
    const t3 = setTimeout(() => setCurrentStep(4), 1950)

    return () => {
      clearTimeout(t1)
      clearTimeout(t2)
      clearTimeout(t3)
    }
  }, [])

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-6 sm:p-7 max-w-md mx-auto shadow-panel text-center text-chalk">
      {/* Thumbnail Preview with thin violet border & glow */}
      {previewUrl && (
        <div className="w-16 h-16 mx-auto rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx mb-4">
          <img src={previewUrl} alt="Target" className="w-full h-full object-cover" />
        </div>
      )}

      <h3 className="font-heading font-bold text-base sm:text-lg text-chalk mb-1">
        Executing forensic pipeline
      </h3>
      <p className="text-xs font-mono text-chalk/70 mb-5">
        Multi-domain spectral and spatial analysis in progress.
      </p>

      {/* Checklist */}
      <div className="space-y-3 text-left max-w-sm mx-auto mb-5 font-mono text-xs">
        {STEPS.map((step) => {
          const isDone = currentStep > step.id
          const isCurrent = currentStep === step.id

          return (
            <div key={step.id} className="flex items-center gap-3">
              <div
                className={`w-5 h-5 rounded flex items-center justify-center shrink-0 text-[10px] font-mono transition-colors ${
                  isDone
                    ? 'bg-violet text-chalk font-bold shadow-violet-glow'
                    : isCurrent
                    ? 'bg-chalk text-onyx font-bold'
                    : 'bg-chalk/10 text-chalk/50 border border-chalk/15'
                }`}
              >
                {isDone ? (
                  <Check className="w-3 h-3 stroke-[3]" />
                ) : isCurrent ? (
                  <Loader2 className="w-3 h-3 animate-spin stroke-[2.5]" />
                ) : (
                  step.id
                )}
              </div>
              <span
                className={`transition-colors ${
                  isDone
                    ? 'text-chalk'
                    : isCurrent
                    ? 'text-chalk font-bold'
                    : 'text-chalk/50'
                }`}
              >
                {step.label}
              </span>
            </div>
          )
        })}
      </div>

      {/* Cancel Button */}
      {onCancel && (
        <button
          onClick={onCancel}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-mono text-chalk/70 hover:text-chalk hover:bg-chalk/10 transition-colors focus-ring border border-chalk/15"
        >
          <X className="w-3.5 h-3.5" />
          Cancel analysis
        </button>
      )}
    </div>
  )
}
