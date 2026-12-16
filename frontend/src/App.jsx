import React, { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  Cpu,
  Database,
  FileSpreadsheet,
  FileText,
  History as HistoryIcon,
  Image as ImageIcon,
  Info,
  ShieldCheck,
  Upload,
} from 'lucide-react'
import RibbonLogo from './components/RibbonLogo'
import ImageAnalysisPage from './components/ImageAnalysisPage'
import NumericalAnalysisPage from './components/NumericalAnalysisPage'
import HistoryPage from './components/HistoryPage'

const NAV_LINKS = [
  { id: 'home', label: 'Home' },
  { id: 'analysis', label: 'Analysis' },
  { id: 'history', label: 'History' },
]

export default function App() {
  const [page, setPage] = useState('home')
  const [analysisMode, setAnalysisMode] = useState('image') // 'image' | 'numerical'

  const [meta, setMeta] = useState(null)
  const [stats, setStats] = useState(null)

  const [patientRefId, setPatientRefId] = useState('PT-2026-001')
  const [selectedModel, setSelectedModel] = useState('Logistic Regression')
  const [imageResult, setImageResult] = useState(null)
  const [numericalResult, setNumericalResult] = useState(null)
  const [historyRefresh, setHistoryRefresh] = useState(0)

  const fetchStats = useCallback(() => {
    fetch('/api/dashboard/stats')
      .then((r) => r.json())
      .then(setStats)
      .catch(() => {})
  }, [])

  useEffect(() => {
    fetch('/api/numerical/metadata')
      .then((r) => r.json())
      .then((data) => {
        setMeta(data)
        if (data.best_model_name) setSelectedModel(data.best_model_name)
      })
      .catch(() => {})

    fetchStats()
  }, [fetchStats])

  const handleRecordSaved = () => {
    fetchStats()
    setHistoryRefresh((n) => n + 1)
  }

  const goToAnalysis = (mode = 'image') => {
    setAnalysisMode(mode)
    setPage('analysis')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="min-h-screen bg-[#F3FAFA] text-[#0F172A] flex flex-col">
      {/* Top Navbar matching reference image */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-teal-100">
        <div className="w-full px-4 sm:px-6 lg:px-10 h-16 flex items-center justify-between gap-4">
          <button onClick={() => setPage('home')} className="cursor-pointer">
            <RibbonLogo size={30} />
          </button>

          <nav className="flex items-center gap-1 sm:gap-4">
            {NAV_LINKS.map((item) => {
              const active = page === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => setPage(item.id)}
                  className={`px-3 py-1.5 text-xs sm:text-sm font-semibold transition cursor-pointer border-b-2 ${
                    active
                      ? 'border-[#0D9488] text-[#0D9488]'
                      : 'border-transparent text-slate-600 hover:text-[#0F172A]'
                  }`}
                >
                  {item.label}
                </button>
              )
            })}
          </nav>

          <button
            onClick={() => goToAnalysis('image')}
            className="px-4 py-2 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs sm:text-sm font-bold shadow-sm transition cursor-pointer"
          >
            Get Started
          </button>
        </div>
      </header>

      <main className="flex-1 w-full px-4 sm:px-6 lg:px-10 py-7 space-y-8">
        {/* HOME PAGE (Panels 1 & 2) */}
        {page === 'home' && (
          <div className="relative space-y-8 animate-fade-in rounded-3xl p-2 sm:p-4 bg-gradient-to-br from-[#E6F7F5]/80 via-[#F3FAFA] to-[#ECFEFF]/90 overflow-hidden">
            {/* Decorative Ambient Medical Background */}
            <div className="pointer-events-none absolute -top-24 -left-24 w-96 h-96 rounded-full bg-[#5EEAD4]/20 blur-3xl" />
            <div className="pointer-events-none absolute top-40 -right-24 w-96 h-96 rounded-full bg-[#0D9488]/10 blur-3xl" />
            <div
              className="pointer-events-none absolute inset-0 opacity-35"
              style={{
                backgroundImage: 'radial-gradient(#0D9488 0.75px, transparent 0.75px)',
                backgroundSize: '22px 22px',
              }}
            />

            {/* Hero Card */}
            <section className="relative z-10 bg-gradient-to-br from-white via-[#F7FEFD] to-[#E6F7F5] rounded-3xl border border-teal-100 shadow-sm p-7 sm:p-10 grid lg:grid-cols-12 gap-8 items-center overflow-hidden">
              <div className="pointer-events-none absolute right-0 top-0 bottom-0 w-1/2 bg-gradient-to-l from-[#CCFBF1]/35 to-transparent" />
              <div className="relative z-10 lg:col-span-7 space-y-5">
                <h1 className="text-3xl sm:text-4xl font-extrabold text-[#0F172A] leading-tight">
                  AI-Based Breast Cancer Early Detection &amp; Risk Classification
                </h1>
                <p className="text-sm sm:text-base text-slate-600 leading-relaxed max-w-xl">
                  A unified AI system that analyzes breast scan images using Deep Learning and
                  diagnostic measurements using Machine Learning to predict tumor classification.
                </p>
                <div className="flex flex-wrap gap-3 pt-1">
                  <button
                    onClick={() => goToAnalysis('image')}
                    className="px-6 py-3 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-sm font-bold shadow-sm transition cursor-pointer"
                  >
                    Start Analysis →
                  </button>
                  <button
                    onClick={() => setPage('history')}
                    className="px-6 py-3 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 text-sm font-bold transition cursor-pointer"
                  >
                    View History
                  </button>
                </div>
              </div>

              {/* Clean Clinical Teal SVG Illustration */}
              <div className="lg:col-span-5 flex justify-center">
                <div className="w-full max-w-xs rounded-2xl bg-gradient-to-br from-[#CCFBF1] via-[#E6F7F5] to-[#F0FDFA] p-6 border border-teal-100 flex flex-col items-center text-center space-y-3">
                  <svg viewBox="0 0 180 140" className="w-44 h-36">
                    <circle cx="90" cy="70" r="56" fill="#99F6E4" opacity="0.45" />
                    <circle cx="90" cy="70" r="40" fill="#5EEAD4" opacity="0.35" />
                    <rect x="48" y="34" width="84" height="72" rx="12" fill="#FFFFFF" stroke="#0D9488" strokeWidth="2.5" />
                    <circle cx="90" cy="66" r="16" fill="#CCFBF1" stroke="#0D9488" strokeWidth="2.5" />
                    <path d="M83 66L88 71L98 61" stroke="#0D9488" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
                    <rect x="64" y="90" width="52" height="6" rx="3" fill="#0D9488" opacity="0.3" />
                  </svg>
                  <div className="text-xs font-bold text-[#0F766E]">
                    {stats
                      ? `${stats.total_analyses} Total Predictions Stored`
                      : 'Deep Learning + WDBC ML Ready'}
                  </div>
                </div>
              </div>
            </section>

            {/* 3 Feature Summary Cards (Panel 1) */}
            <section className="grid md:grid-cols-3 gap-5">
              <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm text-center space-y-2.5">
                <div className="w-11 h-11 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center mx-auto">
                  <ImageIcon size={22} />
                </div>
                <h3 className="font-bold text-base text-[#0F172A]">Image Analysis</h3>
                <p className="text-xs text-slate-500">
                  Analyze breast ultrasound scans using Deep Learning (ResNet18).
                </p>
              </div>
              <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm text-center space-y-2.5">
                <div className="w-11 h-11 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center mx-auto">
                  <FileSpreadsheet size={22} />
                </div>
                <h3 className="font-bold text-base text-[#0F172A]">Numerical Analysis</h3>
                <p className="text-xs text-slate-500">
                  Predict using 10 Mean diagnostic features from WDBC.
                </p>
              </div>
              <div className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm text-center space-y-2.5">
                <div className="w-11 h-11 rounded-xl bg-teal-50 text-[#0D9488] flex items-center justify-center mx-auto">
                  <HistoryIcon size={22} />
                </div>
                <h3 className="font-bold text-base text-[#0F172A]">History &amp; PDF Reports</h3>
                <p className="text-xs text-slate-500">
                  Review previous predictions and download detailed PDF reports.
                </p>
              </div>
            </section>

            {/* Choose an Analysis Method (Panel 2) */}
            <section className="space-y-4">
              <div className="text-center">
                <h2 className="text-2xl font-extrabold text-[#0F172A]">Choose an Analysis Method</h2>
                <p className="text-xs sm:text-sm text-slate-500 mt-1">
                  Select either image-based or numerical data-based analysis to predict tumor
                  classification.
                </p>
              </div>

              <div className="grid md:grid-cols-2 gap-6">
                <div className="bg-white rounded-2xl p-7 border border-teal-100 shadow-sm text-center space-y-4 flex flex-col justify-between">
                  <div className="space-y-3">
                    <div className="w-14 h-14 rounded-2xl bg-teal-50 text-[#0D9488] flex items-center justify-center mx-auto">
                      <ImageIcon size={28} />
                    </div>
                    <h3 className="font-extrabold text-lg text-[#0F172A]">
                      Image-Based Analysis (Deep Learning)
                    </h3>
                    <p className="text-xs text-slate-500 max-w-sm mx-auto">
                      Upload a breast ultrasound scan to predict Normal, Benign, or Malignant.
                    </p>
                  </div>
                  <div>
                    <button
                      onClick={() => goToAnalysis('image')}
                      className="px-6 py-2.5 rounded-xl bg-[#0D9488] hover:bg-[#0F766E] text-white text-xs font-bold cursor-pointer"
                    >
                      Analyze Image →
                    </button>
                  </div>
                </div>

                <div className="bg-white rounded-2xl p-7 border border-teal-100 shadow-sm text-center space-y-4 flex flex-col justify-between">
                  <div className="space-y-3">
                    <div className="w-14 h-14 rounded-2xl bg-teal-50 text-[#0D9488] flex items-center justify-center mx-auto">
                      <Database size={28} />
                    </div>
                    <h3 className="font-extrabold text-lg text-[#0F172A]">
                      Numerical / CSV Analysis (Machine Learning)
                    </h3>
                    <p className="text-xs text-slate-500 max-w-sm mx-auto">
                      Enter 30 diagnostic features (WDBC) or upload a CSV file for prediction.
                    </p>
                  </div>
                  <div>
                    <button
                      onClick={() => goToAnalysis('numerical')}
                      className="px-6 py-2.5 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-[#0F172A] text-xs font-bold cursor-pointer"
                    >
                      Analyze Data →
                    </button>
                  </div>
                </div>
              </div>
            </section>

            {/* How It Works (Panel 2 bottom) */}
            <section className="bg-white rounded-2xl p-6 border border-teal-100 shadow-sm space-y-4">
              <h3 className="font-bold text-sm text-[#0F172A]">How It Works</h3>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {[
                  { icon: Upload, title: '1. Input', sub: '(Image / Data)' },
                  { icon: Cpu, title: '2. AI Analysis', sub: '(CNN / ML)' },
                  { icon: ShieldCheck, title: '3. Prediction', sub: '(Benign / Malignant)' },
                  { icon: FileText, title: '4. Report', sub: '(History & PDF)' },
                ].map((s) => {
                  const Icon = s.icon
                  return (
                    <div
                      key={s.title}
                      className="rounded-xl bg-[#F4FAFA] border border-teal-100 p-4 text-center space-y-1.5"
                    >
                      <div className="w-9 h-9 rounded-lg bg-teal-100 text-[#0D9488] flex items-center justify-center mx-auto">
                        <Icon size={18} />
                      </div>
                      <div className="text-xs font-bold text-[#0F172A]">{s.title}</div>
                      <div className="text-[11px] text-slate-500">{s.sub}</div>
                    </div>
                  )
                })}
              </div>
            </section>

            {/* Disclaimer Banner (Panel 1 bottom) */}
            <div className="rounded-2xl bg-[#E6F7F5] border border-teal-200 p-4 flex items-start gap-3 text-xs text-slate-700">
              <Info className="text-[#0D9488] shrink-0 mt-0.5" size={18} />
              <div>
                <strong>Academic Research Prototype:</strong> This system provides AI-based
                predictions for educational and decision-support purposes only and is not a
                substitute for professional medical diagnosis.
              </div>
            </div>
          </div>
        )}

        {/* ANALYSIS PAGE (Panels 3, 4, 5, 6) */}
        {page === 'analysis' && (
          <div className="space-y-6 animate-fade-in">
            <div className="flex flex-wrap items-center justify-between gap-3 bg-white rounded-2xl p-2 border border-teal-100 shadow-sm">
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => setAnalysisMode('image')}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-bold transition cursor-pointer ${
                    analysisMode === 'image'
                      ? 'bg-[#0D9488] text-white shadow-sm'
                      : 'text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <ImageIcon size={16} /> Image-Based Analysis
                </button>
                <button
                  onClick={() => setAnalysisMode('numerical')}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs sm:text-sm font-bold transition cursor-pointer ${
                    analysisMode === 'numerical'
                      ? 'bg-[#0D9488] text-white shadow-sm'
                      : 'text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <Activity size={16} /> Numerical / CSV Analysis
                </button>
              </div>
              <button
                onClick={() => setPage('history')}
                className="px-3.5 py-2 rounded-xl bg-teal-50 text-[#0F766E] text-xs font-bold hover:bg-teal-100 transition cursor-pointer"
              >
                View History &amp; Reports →
              </button>
            </div>

            {analysisMode === 'image' ? (
              <ImageAnalysisPage
                patientRefId={patientRefId}
                setPatientRefId={setPatientRefId}
                imageResult={imageResult}
                setImageResult={setImageResult}
                onRecordSaved={handleRecordSaved}
              />
            ) : (
              <NumericalAnalysisPage
                meta={meta}
                patientRefId={patientRefId}
                setPatientRefId={setPatientRefId}
                selectedModel={selectedModel}
                setSelectedModel={setSelectedModel}
                numericalResult={numericalResult}
                setNumericalResult={setNumericalResult}
                onRecordSaved={handleRecordSaved}
              />
            )}
          </div>
        )}

        {/* HISTORY PAGE (Panel 8) */}
        {page === 'history' && (
          <HistoryPage refreshTrigger={historyRefresh} onRecordChanged={fetchStats} />
        )}
      </main>

      <footer className="border-t border-teal-100 bg-white px-6 py-4 text-center text-xs text-slate-500">
        BreastCare AI — Academic Research Prototype. Not a substitute for professional medical
        diagnosis.
      </footer>
    </div>
  )
}
