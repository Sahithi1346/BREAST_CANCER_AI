import React, { useRef, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Download,
  Image as ImageIcon,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react'

const ALLOWED_TYPES = ['image/png', 'image/jpeg', 'image/bmp', 'image/webp']
const MAX_SIZE_BYTES = 10 * 1024 * 1024

export default function ImageAnalysisPage({
  patientRefId,
  setPatientRefId,
  imageResult,
  setImageResult,
  onRecordSaved,
}) {
  const [modality, setModality] = useState('ultrasound')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [sampleClass, setSampleClass] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const fileInputRef = useRef(null)

  const currentStep = imageResult ? 4 : loading ? 3 : previewUrl ? 2 : 1

  const handleFileChange = (e) => {
    setError('')
    const file = e.target.files?.[0]
    if (!file) return

    if (!ALLOWED_TYPES.includes(file.type)) {
      setError('Unsupported format. Please upload PNG, JPG, JPEG, BMP, or WEBP.')
      return
    }
    if (file.size > MAX_SIZE_BYTES) {
      setError('Image size exceeds the 10 MB limit.')
      return
    }

    setSelectedFile(file)
    setSampleClass(null)
    setPreviewUrl(URL.createObjectURL(file))
    setImageResult(null)
  }

  const handleLoadSample = (cls) => {
    setError('')
    setModality('ultrasound')
    setSelectedFile(null)
    setSampleClass(cls)
    setPreviewUrl(`/api/image/sample/${cls}?t=${Date.now()}`)
    setImageResult(null)
  }

  const handleReset = () => {
    setSelectedFile(null)
    setSampleClass(null)
    setPreviewUrl(null)
    setImageResult(null)
    setError('')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const handleAnalyze = async () => {
    if (modality === 'mammogram') {
      setError(
        'Mammogram CNN model is not yet integrated. Please switch to Ultrasound or register a dedicated mammography model.'
      )
      return
    }
    if (!selectedFile && !sampleClass) {
      setError('Please upload a breast scan image or select a sample image first.')
      return
    }

    setError('')
    setLoading(true)

    try {
      const formData = new FormData()
      if (selectedFile) {
        formData.append('file', selectedFile)
      } else if (sampleClass) {
        formData.append('sample_class', sampleClass)
      }
      formData.append('modality', modality)
      formData.append('patient_ref_id', patientRefId || 'PT-2026-001')
      formData.append('save_history', 'true')

      const [res] = await Promise.all([
        fetch('/api/image/analyze', {
          method: 'POST',
          body: formData,
        }),
        new Promise((resolve) => setTimeout(resolve, 900)),
      ])
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Image analysis failed.')
      }
      setImageResult({ ...data, original_preview: previewUrl })
      if (onRecordSaved) onRecordSaved()
    } catch (err) {
      setError(err.message || 'Failed to analyze image.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Header + 4-Step Progress Bar (Panel 3) */}
      <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center shrink-0">
              <ImageIcon size={20} />
            </div>
            <div>
              <h2 className="text-xl font-extrabold text-[#0F172A]">
                Image-Based Analysis (Deep Learning)
              </h2>
              <p className="text-xs sm:text-sm text-slate-500">
                Upload a breast scan image for tumor classification.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <input
              type="text"
              value={patientRefId}
              onChange={(e) => setPatientRefId(e.target.value)}
              placeholder="Patient Ref ID"
              className="px-3 py-2 rounded-xl border border-slate-200 text-xs font-semibold text-[#0F172A] focus:outline-none focus:ring-2 focus:ring-[#0D9488] w-32"
            />
          </div>
        </div>

        {/* Stepper */}
        <div className="grid grid-cols-4 gap-2 pt-1">
          {[
            { num: 1, label: 'Upload Image' },
            { num: 2, label: 'Preprocess' },
            { num: 3, label: 'Analyze (DL)' },
            { num: 4, label: 'Results' },
          ].map((st) => {
            const active = currentStep >= st.num
            return (
              <div key={st.num} className="flex items-center gap-2">
                <div
                  className={`w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold shrink-0 ${
                    active ? 'bg-[#0D9488] text-white' : 'bg-slate-200 text-slate-600'
                  }`}
                >
                  {st.num}
                </div>
                <span
                  className={`text-xs font-semibold truncate ${
                    active ? 'text-[#0F172A]' : 'text-slate-400'
                  }`}
                >
                  {st.label}
                </span>
              </div>
            )
          })}
        </div>
      </div>

      {/* If no result yet: Upload + Processing Workflow */}
      {!imageResult ? (
        <div className="space-y-6">
          {/* Upload Dropzone */}
          <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm flex flex-col justify-between gap-4">
              {!previewUrl ? (
                <label className="flex-1 flex flex-col items-center justify-center border-2 border-dashed border-teal-200 hover:border-[#0D9488] rounded-2xl p-8 bg-[#F4FAFA] cursor-pointer transition text-center min-h-[230px]">
                  <div className="w-12 h-12 rounded-2xl bg-teal-100 text-[#0D9488] flex items-center justify-center mb-3">
                    <Upload size={24} />
                  </div>
                  <div className="font-bold text-base text-[#0F172A]">Upload Breast Ultrasound Scan</div>
                  <div className="text-xs text-slate-500 mt-1">
                    PNG, JPG, JPEG, BMP, WEBP (Max 10 MB)
                  </div>
                  <span className="mt-4 inline-flex items-center gap-2 px-5 py-2 rounded-xl bg-[#0D9488] text-white text-xs font-bold shadow-sm">
                    Choose File
                  </span>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".png,.jpg,.jpeg,.bmp,.webp"
                    onChange={handleFileChange}
                    className="hidden"
                  />
                </label>
              ) : (
                <div className="space-y-3">
                  <div className="relative rounded-2xl overflow-hidden bg-slate-950 border border-slate-200 flex items-center justify-center h-64">
                    <img
                      src={previewUrl}
                      alt="Selected Scan"
                      className={`max-h-64 object-contain transition-all duration-300 ${
                        loading ? 'brightness-90 scale-[1.01]' : ''
                      }`}
                    />
                    {loading && (
                      <div className="absolute inset-0 pointer-events-none bg-teal-500/10">
                        {/* Sweeping Laser Scan Line */}
                        <div
                          className="animate-scan-line absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-[#2DD4BF] to-transparent"
                          style={{
                            boxShadow: '0 0 18px 4px rgba(45, 212, 191, 0.75)',
                          }}
                        />
                        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 px-3.5 py-1 rounded-full bg-[#0F172A]/85 border border-teal-400/50 text-[#5EEAD4] text-[11px] font-bold tracking-wide flex items-center gap-2 shadow-lg">
                          <span className="w-2 h-2 rounded-full bg-[#2DD4BF] animate-ping" />
                          AI Scanning Tissue Patterns...
                        </div>
                      </div>
                    )}
                  </div>
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-600">
                      {selectedFile ? selectedFile.name : `Sample BUSI (${sampleClass})`}
                    </span>
                    <div className="flex gap-2">
                      <label className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-200 font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer">
                        <RefreshCw size={12} /> Replace
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept=".png,.jpg,.jpeg,.bmp,.webp"
                          onChange={handleFileChange}
                          className="hidden"
                        />
                      </label>
                      <button
                        type="button"
                        onClick={handleReset}
                        className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-red-200 font-semibold text-red-600 hover:bg-red-50 cursor-pointer"
                      >
                        <Trash2 size={12} /> Remove
                      </button>
                    </div>
                  </div>
                </div>
              )}
          </div>

          {error && (
            <div className="rounded-xl bg-red-50 border border-red-200 p-3 text-xs font-semibold text-red-700 flex items-center gap-2">
              <AlertCircle size={16} /> {error}
            </div>
          )}

          {/* Processing Workflow + Analyze Button (Panel 3 bottom) */}
          <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-4">
            <div className="font-bold text-sm text-[#0F172A]">Processing Workflow</div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                { icon: Upload, label: 'Upload & Validate' },
                { icon: Layers, label: 'Resize & Normalize' },
                { icon: Cpu, label: 'Feature Extraction (CNN)' },
                { icon: Sparkles, label: 'Prediction & Grad-CAM' },
              ].map((step) => {
                const Icon = step.icon
                return (
                  <div
                    key={step.label}
                    className="rounded-xl bg-[#F4FAFA] border border-teal-100 p-3 flex items-center gap-2.5"
                  >
                    <div className="w-8 h-8 rounded-lg bg-teal-100 text-[#0D9488] flex items-center justify-center shrink-0">
                      <Icon size={16} />
                    </div>
                    <span className="text-xs font-semibold text-[#0F172A]">{step.label}</span>
                  </div>
                )
              })}
            </div>

            <button
              type="button"
              disabled={loading || modality === 'mammogram'}
              onClick={handleAnalyze}
              className="w-full py-3 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] disabled:opacity-50 text-white font-bold text-sm flex items-center justify-center gap-2 shadow-sm transition cursor-pointer"
            >
              {loading ? (
                <>
                  <Loader2 size={18} className="animate-spin" /> Analyzing Image...
                </>
              ) : (
                <>Analyze Image →</>
              )}
            </button>
          </div>
        </div>
      ) : (
        /* Image Analysis Results View (Panel 5) */
        <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-6">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-extrabold text-[#0F172A] flex items-center gap-2">
              <ImageIcon size={20} className="text-[#0D9488]" /> Image Analysis Results
            </h3>
            <span className="text-xs font-semibold text-slate-500">
              Record: {imageResult.record_id}
            </span>
          </div>

          {/* Side-by-Side Original Scan & Grad-CAM */}
          <div className="grid sm:grid-cols-2 gap-5">
            <div className="space-y-1.5">
              <img
                src={imageResult.original_preview || previewUrl}
                alt="Original Scan"
                className="w-full h-56 object-contain rounded-2xl bg-slate-950 border border-slate-200"
              />
              <div className="text-center text-xs font-semibold text-slate-600">Original Scan</div>
            </div>
            <div className="space-y-1.5">
              <img
                src={imageResult.gradcam_image}
                alt="Grad-CAM Model Attention"
                className="w-full h-56 object-contain rounded-2xl bg-slate-950 border border-teal-200"
              />
              <div className="text-center text-xs font-semibold text-[#0D9488]">
                Grad-CAM (Model Attention)
              </div>
            </div>
          </div>

          {/* Prediction & Confidence Banner */}
          <div
            className={`rounded-2xl p-5 border flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
              imageResult.prediction === 'Malignant'
                ? 'bg-red-50 border-red-200'
                : imageResult.prediction === 'Normal'
                  ? 'bg-teal-50 border-teal-200'
                  : 'bg-emerald-50 border-emerald-200'
            }`}
          >
            <div className="flex items-center gap-3">
              {imageResult.prediction === 'Malignant' ? (
                <ShieldAlert className="text-red-600" size={30} />
              ) : (
                <CheckCircle2
                  className={imageResult.prediction === 'Normal' ? 'text-[#0D9488]' : 'text-emerald-600'}
                  size={30}
                />
              )}
              <div>
                <div className="text-xs font-bold uppercase text-slate-500">Prediction</div>
                <div
                  className={`text-2xl font-extrabold ${
                    imageResult.prediction === 'Malignant'
                      ? 'text-red-700'
                      : imageResult.prediction === 'Normal'
                        ? 'text-[#0F766E]'
                        : 'text-emerald-700'
                  }`}
                >
                  {imageResult.prediction}
                </div>
              </div>
            </div>

            <div className="sm:text-right">
              <div className="text-xs font-bold uppercase text-slate-500">Confidence</div>
              <div className="text-2xl font-extrabold text-[#0F172A]">
                {(imageResult.confidence * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="grid sm:grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-[#F4FAFA] border border-teal-100">
              <span className="text-slate-500">Model Used:</span>{' '}
              <strong className="text-[#0F172A]">{imageResult.model_used}</strong>
            </div>
            <div className="p-3 rounded-xl bg-[#F4FAFA] border border-teal-100">
              <span className="text-slate-500">Image Type:</span>{' '}
              <strong className="text-[#0F172A]">
                {imageResult.modality} (Class: {imageResult.raw_class})
              </strong>
            </div>
          </div>

          {/* Key Insights */}
          <div className="rounded-2xl bg-[#F4FAFA] border border-teal-100 p-4 space-y-2">
            <div className="text-xs font-bold text-[#0F766E] uppercase">Key Insights</div>
            <ul className="list-disc pl-4 text-xs text-slate-600 space-y-1">
              <li>
                The highlighted region (red/yellow) in the Grad-CAM map shows the area that most
                influenced the CNN prediction.
              </li>
              <li>
                Model probabilities — Benign:{' '}
                {((imageResult.probabilities?.benign || 0) * 100).toFixed(1)}%, Malignant:{' '}
                {((imageResult.probabilities?.malignant || 0) * 100).toFixed(1)}%, Normal:{' '}
                {((imageResult.probabilities?.normal || 0) * 100).toFixed(1)}%.
              </li>
              <li>
                Model-generated estimate only; consult a qualified radiologist for clinical
                evaluation.
              </li>
            </ul>
          </div>

          {/* Bottom Actions */}
          <div className="flex flex-wrap gap-3">
            {imageResult.record_id && (
              <button
                type="button"
                onClick={() => window.open(`/api/reports/${imageResult.record_id}`, '_blank')}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-xs font-bold text-[#0F172A] cursor-pointer"
              >
                <Download size={14} /> Download Report
              </button>
            )}
            <button
              type="button"
              onClick={handleReset}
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
