import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { AlertCircle } from 'lucide-react'
import Uploader from '../components/Uploader'
import ImagePreview from '../components/ImagePreview'
import ProgressSteps from '../components/ProgressSteps'
import { analyzeImage } from '../lib/api'

export default function Home() {
  const navigate = useNavigate()
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [errorMessage, setErrorMessage] = useState(null)
  const [abortController, setAbortController] = useState(null)

  const handleFileSelect = (file) => {
    setSelectedFile(file)
    setErrorMessage(null)
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
  }

  const handleRemove = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
    setSelectedFile(null)
    setPreviewUrl(null)
    setErrorMessage(null)
  }

  const handleCancel = () => {
    if (abortController) {
      abortController.abort()
    }
    setIsAnalyzing(false)
  }

  const handleAnalyze = async () => {
    if (!selectedFile) return

    setIsAnalyzing(true)
    setErrorMessage(null)
    const controller = new AbortController()
    setAbortController(controller)

    try {
      const result = await analyzeImage(selectedFile, { signal: controller.signal })
      navigate(`/result/${result.report_id}`, {
        state: {
          result,
          previewUrl,
          filename: selectedFile.name,
        },
      })
    } catch (err) {
      if (err.name !== 'AbortError') {
        setErrorMessage(err.message || 'Inspection failed. Please verify the backend connection.')
      }
    } finally {
      setIsAnalyzing(false)
      setAbortController(null)
    }
  }

  return (
    <div className="max-w-4xl mx-auto px-4 sm:px-6 py-14 sm:py-20 text-chalk">
      {/* Hero Section */}
      <div className="max-w-3xl mx-auto mb-12 text-center">
        <div className="inline-flex items-center gap-2 px-3 py-1 bg-chalk/10 border border-chalk/20 text-chalk font-mono text-xs font-semibold tracking-wide rounded-sm mb-4 shadow-[2px_2px_0px_#121214]">
          <span className="w-2 h-2 rounded-full bg-violet" />
          <span>Forensic Workspace · Single Portrait Analysis</span>
        </div>
        <h1 className="text-3xl sm:text-5xl font-heading font-extrabold text-chalk tracking-tight mb-4">
          Forensic facial image verification
        </h1>
        <p className="text-sm sm:text-base font-mono text-chalk/80 leading-relaxed max-w-2xl mx-auto">
          Multi-stage inspection combining MTCNN face localization, Vision Transformer classification, Grad-CAM explainability, and Error Level Analysis (ELA).
        </p>
      </div>

      {/* Error Alert */}
      {errorMessage && (
        <div className="mb-6 p-4 rounded-lg bg-chalk/10 border border-chalk/30 text-chalk text-sm flex items-start justify-between gap-3 max-w-2xl mx-auto font-mono">
          <div className="flex items-start gap-2.5">
            <AlertCircle className="w-5 h-5 shrink-0 mt-0.5 text-chalk" />
            <div>
              <p className="font-bold">Analysis notice</p>
              <p className="mt-0.5 text-chalk/80 text-xs">{errorMessage}</p>
            </div>
          </div>
          <button
            onClick={() => setErrorMessage(null)}
            className="text-violet font-bold hover:underline shrink-0 text-xs focus-ring"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Upload / Analyzing Interaction Card */}
      <div className="max-w-2xl mx-auto mb-12">
        {isAnalyzing ? (
          <ProgressSteps previewUrl={previewUrl} onCancel={handleCancel} />
        ) : selectedFile ? (
          <ImagePreview
            file={selectedFile}
            previewUrl={previewUrl}
            onAnalyze={handleAnalyze}
            onRemove={handleRemove}
          />
        ) : (
          <Uploader onFileSelect={handleFileSelect} />
        )}
      </div>

      {/* Notice footer */}
      <div className="text-center font-mono text-xs text-chalk/60 max-w-xl mx-auto border-t border-chalk/10 pt-6">
        All inference executes in-memory. Automated scores express statistical probabilities, not cryptographic certainty.
      </div>
    </div>
  )
}
