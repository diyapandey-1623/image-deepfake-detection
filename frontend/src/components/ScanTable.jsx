import React, { useState } from 'react'
import { Link } from 'react-router-dom'
import { Search, FileText, ArrowRight } from 'lucide-react'
import { getVerdictData, isFakeVerdict } from '../lib/verdict'
import { formatDateTime } from '../lib/format'
import { getReportPdfUrl } from '../lib/api'

export default function ScanTable({ scans = [] }) {
  const [search, setSearch] = useState('')
  const [filterVerdict, setFilterVerdict] = useState('all')

  const filtered = scans.filter((scan) => {
    const isFake = isFakeVerdict(scan.fake_probability, scan.verdict)
    if (filterVerdict === 'fake' && !isFake) return false
    if (filterVerdict === 'real' && isFake) return false

    if (search.trim()) {
      const q = search.toLowerCase()
      const matchName = String(scan.filename || '').toLowerCase().includes(q)
      const matchId = String(scan.report_id || '').toLowerCase().includes(q)
      return matchName || matchId
    }

    return true
  })

  return (
    <div className="bg-chalk/5 border border-chalk/15 rounded-xl shadow-panel overflow-hidden text-chalk">
      {/* Search and Filters Header */}
      <div className="p-3.5 sm:p-4 border-b border-chalk/15 flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-2.5 bg-chalk/5">
        <div className="relative flex-1 max-w-sm">
          <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-chalk/50" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by filename or report ID..."
            className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-chalk/20 bg-onyx text-chalk placeholder-chalk/40 focus-ring font-mono"
          />
        </div>

        <div className="flex items-center gap-1.5 overflow-x-auto">
          {['all', 'fake', 'real'].map((type) => (
            <button
              key={type}
              onClick={() => setFilterVerdict(type)}
              className={`px-2.5 py-1 rounded-md text-xs font-mono font-medium capitalize transition-all focus-ring whitespace-nowrap ${
                filterVerdict === type
                  ? 'bg-violet text-chalk font-bold shadow-violet-glow'
                  : 'bg-chalk/10 text-chalk/70 hover:text-chalk border border-chalk/20'
              }`}
            >
              {type === 'all' ? 'All records' : type}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        /* Empty State */
        <div className="py-14 px-4 text-center">
          <div className="w-10 h-10 rounded-lg bg-chalk/10 border border-chalk/20 flex items-center justify-center mx-auto mb-2.5 text-chalk/70">
            <FileText className="w-5 h-5 stroke-[2]" />
          </div>
          <h3 className="font-heading font-bold text-sm text-chalk mb-1">
            No matching scan records
          </h3>
          <p className="text-xs font-mono text-chalk/70 max-w-sm mx-auto mb-4">
            {scans.length === 0
              ? 'No inspections recorded yet. Upload an image to view forensic results.'
              : 'Try adjusting the search query or verdict filters.'}
          </p>
          <Link
            to="/detect"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-violet hover:bg-violet-dark text-chalk text-xs font-mono font-bold transition-all shadow-violet-glow border border-violet focus-ring"
          >
            Inspect an image
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>
      ) : (
        <>
          {/* Desktop Table View */}
          <div className="hidden md:block overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-chalk/15 text-chalk/70 font-mono text-[11px] bg-chalk/5">
                  <th className="py-2.5 px-3.5">Filename</th>
                  <th className="py-2.5 px-3.5">Verdict</th>
                  <th className="py-2.5 px-3.5">Probability</th>
                  <th className="py-2.5 px-3.5">Faces</th>
                  <th className="py-2.5 px-3.5">Timestamp</th>
                  <th className="py-2.5 px-3.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-chalk/10 font-mono">
                {filtered.map((scan) => {
                  const v = getVerdictData(scan.fake_probability, scan.verdict)
                  const facesCount = scan.total_faces ?? scan.faces?.length ?? (scan.face_detected || scan.checks?.face_detected ? 1 : 0)
                  const pdfUrl = getReportPdfUrl(scan.report_id)

                  return (
                    <tr key={scan.report_id} className="hover:bg-chalk/5 transition-colors">
                      <td className="py-2.5 px-3.5">
                        <div className="font-heading font-bold text-chalk truncate max-w-[200px]" title={scan.filename}>
                          {scan.filename || 'Untitled'}
                        </div>
                        <div className="text-[10px] text-chalk/60 font-mono">
                          {scan.report_id?.slice(0, 8)}
                        </div>
                      </td>

                      <td className="py-2.5 px-3.5 font-mono">
                        <span
                          className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-bold border ${v.bgColor} ${v.textColor} ${v.borderColor}`}
                        >
                          {v.label}
                        </span>
                      </td>

                      <td className="py-2.5 px-3.5 font-mono font-bold text-chalk tabular-nums">
                        {v.percent}%
                      </td>

                      <td className="py-2.5 px-3.5 text-chalk/70 font-mono">
                        {facesCount} {facesCount === 1 ? 'face' : 'faces'}
                      </td>

                      <td className="py-2.5 px-3.5 text-chalk/60 text-[11px]">
                        {formatDateTime(scan.created_at)}
                      </td>

                      <td className="py-2.5 px-3.5 text-right font-mono">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            to={`/result/${scan.report_id}`}
                            className="px-2 py-1 rounded text-violet hover:underline text-xs transition-colors"
                          >
                            View
                          </Link>
                          <a
                            href={pdfUrl}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="px-2 py-1 rounded text-chalk/70 hover:text-chalk text-xs transition-colors"
                          >
                            PDF
                          </a>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {/* Mobile Card List View */}
          <div className="md:hidden divide-y divide-chalk/10">
            {filtered.map((scan) => {
              const v = getVerdictData(scan.fake_probability, scan.verdict)
              return (
                <div key={scan.report_id} className="p-3.5 space-y-2">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h4 className="font-heading font-bold text-xs text-chalk truncate">
                        {scan.filename || 'Untitled'}
                      </h4>
                      <p className="text-[10px] font-mono text-chalk/60">
                        ID: {scan.report_id?.slice(0, 8)} · {formatDateTime(scan.created_at)}
                      </p>
                    </div>
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono font-bold border shrink-0 ${v.bgColor} ${v.textColor} ${v.borderColor}`}
                    >
                      {v.label} ({v.percent}%)
                    </span>
                  </div>

                  <div className="flex items-center justify-end gap-2 pt-1">
                    <Link
                      to={`/result/${scan.report_id}`}
                      className="px-2.5 py-1 rounded bg-chalk/10 text-violet text-xs font-mono font-semibold"
                    >
                      View report
                    </Link>
                  </div>
                </div>
              )
            })}
          </div>
        </>
      )}
    </div>
  )
}
