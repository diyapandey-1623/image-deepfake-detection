import React, { useState, useEffect } from 'react'
import { History as HistoryIcon, RefreshCw } from 'lucide-react'
import ScanTable from '../components/ScanTable'
import { getHistory } from '../lib/api'

export default function History() {
  const [scans, setScans] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const loadHistory = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await getHistory(100)
      setScans(Array.isArray(data) ? data : [])
    } catch (err) {
      setError(err.message || 'Could not load scan history.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadHistory()
  }, [])

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 py-8 sm:py-10 text-chalk">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between pb-5 border-b border-chalk/15 gap-4 mb-6">
        <div>
          <div className="flex items-center gap-2">
            <HistoryIcon className="w-5 h-5 text-violet stroke-[2]" />
            <h1 className="font-heading font-bold text-xl text-chalk tracking-tight">
              Scan history
            </h1>
          </div>
          <p className="text-xs font-mono text-chalk/70 mt-0.5">
            Audit log of verified image inputs, confidence scores, and diagnostic records.
          </p>
        </div>

        <button
          onClick={loadHistory}
          disabled={loading}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-chalk/10 border border-chalk/20 text-xs font-mono text-chalk hover:bg-chalk/20 transition-colors shadow-panel focus-ring disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-chalk/70 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {loading ? (
        <div className="py-20 text-center">
          <div className="w-6 h-6 border-2 border-chalk border-t-transparent rounded-full animate-spin mx-auto mb-2.5" />
          <p className="text-xs text-chalk/70 font-mono">Retrieving audit records...</p>
        </div>
      ) : error ? (
        <div className="p-6 rounded-xl bg-chalk/5 border border-chalk/20 text-center shadow-panel max-w-md mx-auto">
          <p className="text-xs font-heading font-bold text-chalk mb-1">Could not connect</p>
          <p className="text-xs font-mono text-chalk/70 mb-4">{error}</p>
          <button
            onClick={loadHistory}
            className="px-3.5 py-1.5 rounded-lg bg-violet hover:bg-violet-dark text-chalk text-xs font-mono font-bold border border-violet shadow-violet-glow focus-ring"
          >
            Try again
          </button>
        </div>
      ) : (
        <ScanTable scans={scans} />
      )}
    </div>
  )
}
