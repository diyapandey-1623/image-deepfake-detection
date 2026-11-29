import React from 'react'
import { Trash2, ArrowRight, Check } from 'lucide-react'
import { formatBytes } from '../lib/format'

export default function ImagePreview({ file, previewUrl, onAnalyze, onRemove, disabled = false }) {
  if (!file || !previewUrl) return null

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 w-full max-w-2xl mx-auto shadow-panel">
      <div className="flex flex-col sm:flex-row items-center gap-5">
        {/* Thumbnail Viewport with thin violet border & glow */}
        <div className="w-28 h-28 sm:w-32 sm:h-32 rounded-lg overflow-hidden bg-onyx border border-violet/40 shadow-violet-glow shrink-0 flex items-center justify-center">
          <img
            src={previewUrl}
            alt={file.name || 'Selected file'}
            className="w-full h-full object-cover"
          />
        </div>

        {/* File Meta Info */}
        <div className="flex-1 text-center sm:text-left min-w-0 w-full">
          <div className="flex items-center justify-center sm:justify-start gap-1.5 text-xs font-mono font-semibold text-violet mb-1">
            <Check className="w-4 h-4 stroke-[2.5]" />
            Ready for forensic inspection
          </div>
          <h4 className="font-heading font-bold text-base sm:text-lg text-chalk truncate" title={file.name}>
            {file.name}
          </h4>
          <p className="text-xs text-chalk/70 font-mono mt-0.5">
            {formatBytes(file.size)} · {file.type || 'image/jpeg'}
          </p>

          <div className="flex items-center justify-center sm:justify-start gap-2.5 mt-4">
            <button
              onClick={onAnalyze}
              disabled={disabled}
              className="inline-flex items-center justify-center gap-1.5 px-5 py-2.5 rounded-lg bg-violet hover:bg-violet-dark text-chalk text-xs font-mono font-bold transition-all focus-ring disabled:opacity-50 border border-violet shadow-violet-glow"
            >
              Run inspection
              <ArrowRight className="w-4 h-4 stroke-[2.5]" />
            </button>

            <button
              onClick={onRemove}
              disabled={disabled}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-lg bg-chalk/10 hover:bg-chalk/20 text-chalk text-xs font-mono font-medium transition-colors focus-ring disabled:opacity-50 border border-chalk/20"
              title="Remove this image and choose another"
            >
              <Trash2 className="w-3.5 h-3.5 stroke-[2]" />
              Remove
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
