import React, { useState } from 'react'
import { Eye, Activity } from 'lucide-react'

export default function ImageCompare({ originalUrl, heatmapUrl }) {
  const [blend, setBlend] = useState(50) // 0: 100% original, 100: 100% heatmap
  const [activeTab, setActiveTab] = useState('split') // 'split' or 'slider'

  if (!originalUrl && !heatmapUrl) return null

  if (!originalUrl && heatmapUrl) {
    return (
      <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel text-chalk">
        <h3 className="font-heading font-bold text-sm text-chalk mb-1">
          Grad-CAM activation overlay
        </h3>
        <p className="text-xs font-mono text-chalk/70 mb-4">
          Neural attention heatmap stored with this forensic report.
        </p>
        <div className="max-w-md mx-auto rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx flex items-center justify-center p-2">
          <img src={heatmapUrl} alt="Grad-CAM activation overlay" className="max-h-72 w-auto object-contain rounded" />
        </div>
      </div>
    )
  }

  if (!heatmapUrl) {
    return (
      <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel text-chalk">
        <h3 className="font-heading font-bold text-sm text-chalk mb-1">
          Analyzed image
        </h3>
        <p className="text-xs font-mono text-chalk/70 mb-4">
          Visual input analyzed by the model.
        </p>
        <div className="max-w-md mx-auto rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx flex items-center justify-center p-2">
          <img src={originalUrl} alt="Original" className="max-h-72 w-auto object-contain rounded" />
        </div>
        <p className="text-[11px] text-chalk/60 text-center mt-3 font-mono">
          Note: Grad-CAM heatmap overlay not available for this backbone.
        </p>
      </div>
    )
  }

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-5 sm:p-6 shadow-panel text-chalk">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-4 gap-3 border-b border-chalk/15">
        <div>
          <h3 className="font-heading font-bold text-sm sm:text-base text-chalk">
            Visual inspection &amp; Grad-CAM heatmap
          </h3>
          <p className="text-xs font-mono text-chalk/70 mt-0.5">
            Compare original facial features against neural activation focus regions.
          </p>
        </div>

        {/* Display Mode Toggle */}
        <div className="flex bg-chalk/10 p-0.5 rounded-lg border border-chalk/20 text-xs font-mono">
          <button
            onClick={() => setActiveTab('split')}
            className={`px-3 py-1 rounded-md transition-all ${
              activeTab === 'split' ? 'bg-violet text-chalk font-bold shadow-violet-glow' : 'text-chalk/70 hover:text-chalk'
            }`}
          >
            Side by side
          </button>
          <button
            onClick={() => setActiveTab('slider')}
            className={`px-3 py-1 rounded-md transition-all ${
              activeTab === 'slider' ? 'bg-violet text-chalk font-bold shadow-violet-glow' : 'text-chalk/70 hover:text-chalk'
            }`}
          >
            Blend slider
          </button>
        </div>
      </div>

      {activeTab === 'split' ? (
        /* Side by Side Mode */
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-4">
          {/* Original Card with thin violet glowing border */}
          <div className="flex flex-col">
            <span className="text-xs font-mono font-medium text-chalk mb-2 flex items-center gap-1.5">
              <Eye className="w-3.5 h-3.5 text-violet stroke-[2]" />
              Original input
            </span>
            <div className="w-full h-64 sm:h-72 rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx flex items-center justify-center p-2">
              <img
                src={originalUrl}
                alt="Original uploaded"
                className="max-h-full max-w-full object-contain rounded"
              />
            </div>
            <span className="text-[11px] font-mono text-chalk/60 mt-2 text-center">Unmodified facial photograph</span>
          </div>

          {/* Heatmap Card with thin violet glowing border */}
          <div className="flex flex-col">
            <span className="text-xs font-mono font-medium text-chalk mb-2 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-violet stroke-[2]" />
              Grad-CAM activation overlay
            </span>
            <div className="w-full h-64 sm:h-72 rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx flex items-center justify-center p-2">
              <img
                src={heatmapUrl}
                alt="Grad-CAM activation overlay"
                className="max-h-full max-w-full object-contain rounded"
              />
            </div>
            <span className="text-[11px] font-mono text-chalk/70 mt-2 text-center">
              <span className="text-violet font-bold">Peak focus (&ge;50%)</span> &middot; <span className="text-chalk font-bold">Moderate focus (25-50%)</span> &middot; <span className="text-chalk/60">Diffuse focus (&lt;25%)</span>
            </span>
          </div>
        </div>
      ) : (
        /* Blend Slider Mode with thin violet glowing border */
        <div className="pt-4 max-w-lg mx-auto space-y-4">
          <div className="relative w-full h-72 sm:h-80 rounded-lg overflow-hidden border border-violet/40 shadow-violet-glow bg-onyx flex items-center justify-center p-2">
            <img
              src={originalUrl}
              alt="Original"
              className="absolute max-h-full max-w-full object-contain"
            />
            <img
              src={heatmapUrl}
              alt="Grad-CAM"
              className="absolute max-h-full max-w-full object-contain transition-opacity duration-75"
              style={{ opacity: blend / 100 }}
            />
          </div>

          <div className="space-y-1.5 font-mono">
            <div className="flex justify-between text-xs text-chalk/70">
              <span>Original (0%)</span>
              <span className="text-chalk font-bold">Blend: {blend}%</span>
              <span>Heatmap (100%)</span>
            </div>
            <input
              type="range"
              min="0"
              max="100"
              value={blend}
              onChange={(e) => setBlend(Number(e.target.value))}
              className="w-full accent-violet cursor-pointer"
            />
          </div>
        </div>
      )}
    </div>
  )
}
