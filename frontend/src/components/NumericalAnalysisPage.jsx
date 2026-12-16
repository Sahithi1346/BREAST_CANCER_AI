import React, { useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  Database,
  Download,
  Loader2,
  Plus,
  ShieldAlert,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const MEAN_10_GROUP = {
  id: 'mean',
  title: 'Mean Features (10)',
  keys: [
    'radius_mean',
    'texture_mean',
    'perimeter_mean',
    'area_mean',
    'smoothness_mean',
    'compactness_mean',
    'concavity_mean',
    'concave points_mean',
    'symmetry_mean',
    'fractal_dimension_mean',
  ],
}

const LABEL_MAP = {
  radius_mean: 'Radius Mean',
  texture_mean: 'Texture Mean',
  perimeter_mean: 'Perimeter Mean',
  area_mean: 'Area Mean',
  smoothness_mean: 'Smoothness Mean',
  compactness_mean: 'Compactness Mean',
  concavity_mean: 'Concavity Mean',
  'concave points_mean': 'Concave Points Mean',
  symmetry_mean: 'Symmetry Mean',
  fractal_dimension_mean: 'Fractal Dimension Mean',
}

function formatFeatureLabel(key) {
  if (LABEL_MAP[key]) return LABEL_MAP[key]
  return key
    .replace('_se', ' (SE)')
    .replace('_mean', ' Mean')
    .replace('_worst', ' (Worst)')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export default function NumericalAnalysisPage({
  meta,
  patientRefId,
  setPatientRefId,
  selectedModel,
  setSelectedModel,
  numericalResult,
  setNumericalResult,
  onRecordSaved,
}) {
  const [features, setFeatures] = useState({})
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const activeMeta = meta?.mean10 || meta
  const featureNames = activeMeta?.feature_names || MEAN_10_GROUP.keys

  useEffect(() => {
    if (activeMeta?.sample_patients?.[0]?.features) {
      setFeatures({ ...activeMeta.sample_patients[0].features })
    }
    if (activeMeta?.best_model_name) {
      setSelectedModel(activeMeta.best_model_name)
    }
  }, [meta])

  const handleAnalyze = async (e) => {
    e.preventDefault()
    setError('')

    const numericFeatures = {}
    for (const key of featureNames) {
      const raw = features[key]
      if (raw === '' || raw === undefined || raw === null) {
        setError(`Please enter a valid number for "${formatFeatureLabel(key)}".`)
        return
      }
      const num = Number(raw)
      if (!Number.isFinite(num) || num < 0) {
        setError(`"${formatFeatureLabel(key)}" must be a non-negative number.`)
        return
      }
      numericFeatures[key] = num
    }

    setLoading(true)
    try {
      const res = await fetch('/api/numerical/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          features: numericFeatures,
          feature_mode: 'mean10',
          model_name: selectedModel || activeMeta?.best_model_name,
          patient_ref_id: patientRefId || 'PT-2026-001',
          save_history: true,
        }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Prediction failed.')
      setNumericalResult(data)
      if (onRecordSaved) onRecordSaved()
    } catch (err) {
      setError(err.message || 'Failed to analyze clinical features.')
    } finally {
      setLoading(false)
    }
  }

  const topFeaturesData = (numericalResult?.top_contributions || []).slice(0, 5).map((c) => ({
    name: formatFeatureLabel(c.feature),
    score: Number(Math.abs(c.impact).toFixed(2)),
  }))

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header Card */}
      <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center shrink-0">
              <Database size={20} />
            </div>
            <div>
              <h2 className="text-xl font-extrabold text-[#0F172A]">
                Numerical Analysis (Machine Learning)
              </h2>
              <p className="text-xs sm:text-sm text-slate-500">
                Enter the 10 Mean diagnostic features to predict Benign or Malignant.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <input
              type="text"
              value={patientRefId}
              onChange={(e) => setPatientRefId(e.target.value)}
              placeholder="Patient Ref ID"
              className="px-3 py-2 rounded-xl border border-slate-200 text-xs font-semibold text-[#0F172A] w-32"
            />
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-red-50 border border-red-200 p-3 text-xs font-semibold text-red-700 flex items-center gap-2">
          <AlertCircle size={16} /> {error}
        </div>
      )}

      {!numericalResult ? (
        <form onSubmit={handleAnalyze} className="space-y-4">
          <div className="bg-white rounded-2xl border border-teal-100 shadow-sm overflow-hidden">
            <div className="px-5 py-4 font-bold text-sm text-[#0F172A] border-b border-teal-50">
              {MEAN_10_GROUP.title}
            </div>
            <div className="px-5 pb-5 pt-3 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
              {MEAN_10_GROUP.keys.map((key, i) => (
                <div key={key}>
                  <label className="block text-[11px] font-semibold text-slate-600 mb-1 truncate">
                    {i + 1}. {formatFeatureLabel(key)}
                  </label>
                  <input
                    type="number"
                    step="any"
                    min="0"
                    value={features[key] ?? ''}
                    onChange={(e) =>
                      setFeatures((prev) => ({ ...prev, [key]: e.target.value }))
                    }
                    className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-[#0D9488]"
                  />
                </div>
              ))}
            </div>
          </div>

          <div className="pt-1">
            <button
              type="submit"
              disabled={loading}
              className="w-full py-3 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs font-bold flex items-center justify-center gap-2 shadow-sm cursor-pointer disabled:opacity-50"
            >
              {loading ? <Loader2 size={16} className="animate-spin" /> : null}
              Analyze Data →
            </button>
          </div>
        </form>
      ) : (
        <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-6">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-extrabold text-[#0F172A] flex items-center gap-2">
              <Activity size={20} className="text-[#0D9488]" /> Numerical Analysis Results
            </h3>
            <span className="text-xs font-semibold text-slate-500">
              Record: {numericalResult.record_id}
            </span>
          </div>

          <div
            className={`rounded-2xl p-5 border flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
              numericalResult.prediction === 'Malignant'
                ? 'bg-red-50 border-red-200'
                : 'bg-emerald-50 border-emerald-200'
            }`}
          >
            <div className="flex items-center gap-3">
              {numericalResult.prediction === 'Malignant' ? (
                <ShieldAlert className="text-red-600" size={30} />
              ) : (
                <CheckCircle2 className="text-emerald-600" size={30} />
              )}
              <div>
                <div className="text-xs font-bold uppercase text-slate-500">Prediction</div>
                <div
                  className={`text-2xl font-extrabold ${
                    numericalResult.prediction === 'Malignant'
                      ? 'text-red-700'
                      : 'text-emerald-700'
                  }`}
                >
                  {numericalResult.prediction}
                </div>
              </div>
            </div>

            <div className="sm:text-right">
              <div className="text-xs font-bold uppercase text-slate-500">Confidence</div>
              <div className="text-2xl font-extrabold text-[#0F172A]">
                {(numericalResult.confidence * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="grid sm:grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-[#F4FAFA] border border-teal-100">
              <span className="text-slate-500">Model Used:</span>{' '}
              <strong className="text-[#0F172A]">{numericalResult.model_used}</strong>
            </div>
            <div className="p-3 rounded-xl bg-[#F4FAFA] border border-teal-100">
              <span className="text-slate-500">Input:</span>{' '}
              <strong className="text-[#0F172A]">{numericalResult.modality}</strong>
            </div>
          </div>

          <div>
            <div className="text-xs font-bold uppercase text-slate-600 mb-2">
              Top Influential Features
            </div>
            <div className="h-56">
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={topFeaturesData} layout="vertical" margin={{ left: 30, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="name" type="category" width={145} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="score" fill="#0D9488" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl bg-[#F4FAFA] border border-teal-100 p-4 text-xs text-slate-600 space-y-1">
            <div className="font-bold text-[#0F766E] uppercase">Explanation</div>
            <p>
              The measurements above had the strongest influence on the{' '}
              <strong>{numericalResult.model_used}</strong> classification.{' '}
              {numericalResult.disclaimer}
            </p>
          </div>

          <div className="flex flex-wrap gap-3">
            {numericalResult.record_id && (
              <button
                type="button"
                onClick={() => window.open(`/api/reports/${numericalResult.record_id}`, '_blank')}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-xs font-bold text-[#0F172A] cursor-pointer"
              >
                <Download size={14} /> Download Report
              </button>
            )}
            <button
              type="button"
              onClick={() => setNumericalResult(null)}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs font-bold cursor-pointer"
            >
              <Plus size={14} /> New Analysis
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
