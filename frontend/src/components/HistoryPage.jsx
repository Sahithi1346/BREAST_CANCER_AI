import React, { useEffect, useState } from 'react'
import { Download, Eye, FileText, History, Search, Trash2, X } from 'lucide-react'

export default function HistoryPage({ refreshTrigger, onRecordChanged }) {
  const [records, setRecords] = useState([])
  const [search, setSearch] = useState('')
  const [typeFilter, setTypeFilter] = useState('all')
  const [predFilter, setPredFilter] = useState('all')
  const [selectedRecord, setSelectedRecord] = useState(null)
  const [deleteTarget, setDeleteTarget] = useState(null)

  const loadHistory = async () => {
    const params = new URLSearchParams()
    if (search.trim()) params.set('search', search.trim())
    if (typeFilter !== 'all') params.set('analysis_type', typeFilter)
    if (predFilter !== 'all') params.set('prediction', predFilter)

    try {
      const res = await fetch(`/api/history?${params.toString()}`)
      if (!res.ok) throw new Error('Failed to load history')
      const data = await res.json()
      setRecords(data.records || [])
    } catch {
      setRecords([])
    }
  }

  useEffect(() => {
    loadHistory()
  }, [search, typeFilter, predFilter, refreshTrigger])

  const handleViewDetails = async (id) => {
    const res = await fetch(`/api/history/${id}`)
    if (res.ok) {
      const data = await res.json()
      setSelectedRecord(data)
    }
  }

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return
    await fetch(`/api/history/${deleteTarget.id}`, { method: 'DELETE' })
    setDeleteTarget(null)
    if (selectedRecord?.id === deleteTarget.id) setSelectedRecord(null)
    loadHistory()
    if (onRecordChanged) onRecordChanged()
  }

  return (
    <div className="space-y-6 animate-fade-in">
      <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-5">
        <div className="flex items-start gap-3">
          <div className="w-10 h-10 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center shrink-0">
            <History size={20} />
          </div>
          <div>
            <h2 className="text-xl font-extrabold text-[#0F172A]">Analysis History</h2>
            <p className="text-xs sm:text-sm text-slate-500">
              View all previous predictions, filter records and download reports.
            </p>
          </div>
        </div>

        {/* Search & Filters */}
        <div className="grid sm:grid-cols-3 gap-3">
          <div className="relative">
            <Search size={15} className="absolute left-3 top-2.5 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search by Patient Ref ID..."
              className="w-full pl-9 pr-3 py-2 rounded-xl border border-slate-200 text-xs sm:text-sm focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
            />
          </div>
          <select
            value={typeFilter}
            onChange={(e) => setTypeFilter(e.target.value)}
            className="px-3 py-2 rounded-xl border border-slate-200 text-xs sm:text-sm bg-white"
          >
            <option value="all">All Types</option>
            <option value="image">Image</option>
            <option value="numerical">Numerical</option>
          </select>
          <select
            value={predFilter}
            onChange={(e) => setPredFilter(e.target.value)}
            className="px-3 py-2 rounded-xl border border-slate-200 text-xs sm:text-sm bg-white"
          >
            <option value="all">All Predictions</option>
            <option value="normal">Normal</option>
            <option value="benign">Benign</option>
            <option value="malignant">Malignant</option>
          </select>
        </div>

        {/* Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500 uppercase">
                <th className="py-3 pr-3">Patient ID</th>
                <th className="py-3 pr-3">Type</th>
                <th className="py-3 pr-3">Prediction</th>
                <th className="py-3 pr-3">Model Used</th>
                <th className="py-3 pr-3">Confidence</th>
                <th className="py-3 pr-3">Date &amp; Time</th>
                <th className="py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {records.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm text-slate-500">
                    No prediction records yet. Run an Image or Numerical analysis to see records here.
                  </td>
                </tr>
              ) : (
                records.map((rec) => (
                  <tr key={rec.id} className="hover:bg-[#F4FAFA]">
                    <td className="py-3 pr-3 font-bold text-[#0F172A]">{rec.patient_ref_id}</td>
                    <td className="py-3 pr-3 capitalize text-slate-600">{rec.analysis_type}</td>
                    <td className="py-3 pr-3">
                      <span
                        className={`px-2.5 py-0.5 rounded-full text-xs font-bold ${
                          rec.prediction === 'Malignant'
                            ? 'bg-red-100 text-red-700'
                            : rec.prediction === 'Normal'
                              ? 'bg-teal-100 text-teal-700'
                              : 'bg-emerald-100 text-emerald-700'
                        }`}
                      >
                        {rec.prediction}
                      </span>
                    </td>
                    <td className="py-3 pr-3 text-xs text-slate-600">{rec.model_used}</td>
                    <td className="py-3 pr-3 font-semibold">{(rec.confidence * 100).toFixed(1)}%</td>
                    <td className="py-3 pr-3 text-xs text-slate-500">
                      {new Date(rec.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 text-right space-x-1 whitespace-nowrap">
                      <button
                        onClick={() => handleViewDetails(rec.id)}
                        title="View Details"
                        className="inline-flex p-1.5 rounded-lg text-slate-600 hover:bg-teal-50 hover:text-[#0D9488] cursor-pointer"
                      >
                        <Eye size={16} />
                      </button>
                      <button
                        onClick={() => window.open(`/api/reports/${rec.id}`, '_blank')}
                        title="Download PDF Report"
                        className="inline-flex p-1.5 rounded-lg text-[#0D9488] hover:bg-teal-50 cursor-pointer"
                      >
                        <Download size={16} />
                      </button>
                      <button
                        onClick={() => setDeleteTarget(rec)}
                        title="Delete Record"
                        className="inline-flex p-1.5 rounded-lg text-red-500 hover:bg-red-50 cursor-pointer"
                      >
                        <Trash2 size={16} />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Bottom Generate Detailed Report Banner (Panel 8) */}
      {records.length > 0 && (
        <div className="bg-white rounded-2xl p-5 border border-teal-100 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center shrink-0">
              <FileText size={22} />
            </div>
            <div>
              <h3 className="font-bold text-sm text-[#0F172A]">Generate Detailed Report</h3>
              <p className="text-xs text-slate-500">
                Download a comprehensive PDF report for your latest analysis, including prediction,
                confidence, model info, and explanations.
              </p>
            </div>
          </div>
          <button
            onClick={() => window.open(`/api/reports/${records[0].id}`, '_blank')}
            className="px-4 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs font-bold shrink-0 cursor-pointer"
          >
            Create Report →
          </button>
        </div>
      )}

      {/* View Details Modal */}
      {selectedRecord && (
        <div className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-xl w-full p-6 shadow-xl space-y-4 max-h-[85vh] overflow-y-auto">
            <div className="flex items-center justify-between">
              <h3 className="font-extrabold text-lg text-[#0F172A]">
                Record Details — {selectedRecord.id}
              </h3>
              <button
                onClick={() => setSelectedRecord(null)}
                className="p-1.5 rounded-lg hover:bg-slate-100 cursor-pointer"
              >
                <X size={18} />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-[#F4FAFA]">
                <span className="text-slate-500">Patient Ref:</span>{' '}
                <strong>{selectedRecord.patient_ref_id}</strong>
              </div>
              <div className="p-3 rounded-xl bg-[#F4FAFA]">
                <span className="text-slate-500">Prediction:</span>{' '}
                <strong>{selectedRecord.prediction}</strong> (
                {(selectedRecord.confidence * 100).toFixed(1)}%)
              </div>
              <div className="p-3 rounded-xl bg-[#F4FAFA]">
                <span className="text-slate-500">Modality:</span>{' '}
                <strong>{selectedRecord.modality}</strong>
              </div>
              <div className="p-3 rounded-xl bg-[#F4FAFA]">
                <span className="text-slate-500">Model:</span>{' '}
                <strong>{selectedRecord.model_used}</strong>
              </div>
            </div>

            {selectedRecord.details?.gradcam_image && (
              <div>
                <div className="text-xs font-bold text-[#0D9488] mb-1">Grad-CAM Heatmap</div>
                <img
                  src={selectedRecord.details.gradcam_image}
                  alt="Grad-CAM"
                  className="w-full h-52 object-contain rounded-xl bg-slate-950"
                />
              </div>
            )}

            {selectedRecord.details?.top_contributions && (
              <div>
                <div className="text-xs font-bold text-[#0F172A] mb-2">
                  Top Diagnostic Contributions
                </div>
                <div className="space-y-1 text-xs">
                  {selectedRecord.details.top_contributions.slice(0, 6).map((c) => (
                    <div key={c.feature} className="flex justify-between p-2 rounded-lg bg-[#F4FAFA]">
                      <span>{c.feature}</span>
                      <span className="font-bold">
                        {c.value} ({c.impact >= 0 ? `+${c.impact}` : c.impact})
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            <div className="flex justify-end pt-2">
              <button
                onClick={() => window.open(`/api/reports/${selectedRecord.id}`, '_blank')}
                className="px-4 py-2 rounded-xl bg-[#0D9488] text-white text-xs font-bold cursor-pointer"
              >
                Download PDF Report
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {deleteTarget && (
        <div className="fixed inset-0 z-50 bg-black/40 backdrop-blur-xs flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-sm w-full p-6 shadow-xl space-y-4">
            <h3 className="font-extrabold text-base text-[#0F172A]">Confirm Deletion</h3>
            <p className="text-sm text-slate-600">
              Delete prediction record <strong>{deleteTarget.id}</strong> for{' '}
              <strong>{deleteTarget.patient_ref_id}</strong>?
            </p>
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setDeleteTarget(null)}
                className="px-4 py-2 rounded-xl border border-slate-200 text-xs font-semibold cursor-pointer"
              >
                Cancel
              </button>
              <button
                onClick={handleConfirmDelete}
                className="px-4 py-2 rounded-xl bg-red-600 hover:bg-red-700 text-white text-xs font-bold cursor-pointer"
              >
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
