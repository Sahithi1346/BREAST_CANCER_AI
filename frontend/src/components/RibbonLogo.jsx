import React from 'react'

export default function RibbonLogo({ size = 32 }) {
  return (
    <div className="flex items-center gap-2 select-none">
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-label="BreastCare AI Ribbon"
      >
        <path
          d="M16 4C12.2 4 9.5 6.8 9.5 10.2C9.5 14 13.2 17.3 16 20.4C18.8 17.3 22.5 14 22.5 10.2C22.5 6.8 19.8 4 16 4Z"
          stroke="#0D9488"
          strokeWidth="3.2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <path
          d="M16 20.4L10 28M16 20.4L22 28"
          stroke="#0F766E"
          strokeWidth="3.2"
          strokeLinecap="round"
        />
      </svg>
      <span className="text-lg font-extrabold tracking-tight text-[#0F172A]">
        BreastCare <span className="text-[#0D9488]">AI</span>
      </span>
    </div>
  )
}
