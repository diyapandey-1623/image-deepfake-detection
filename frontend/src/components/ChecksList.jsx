import React from 'react'
import { UploadCloud, ScanFace, Cpu, Eye, Scale } from 'lucide-react'
import FoldText from './FoldText'

export default function ChecksList() {
  const steps = [
    {
      step: '01',
      title: 'Upload & Normalize',
      desc: 'Accepts JPG, PNG, or WEBP up to 10 MB and rotates EXIF orientation before resizing > 1024 px uploads.',
      tag: 'INPUT',
      icon: UploadCloud,
    },
    {
      step: '02',
      title: 'Locate & Crop Face',
      desc: 'MTCNN detects human faces and crops with a +20% margin when the largest face fills <= 55% of the frame.',
      tag: 'MTCNN',
      icon: ScanFace,
    },
    {
      step: '03',
      title: 'Classify & Audit',
      desc: 'Vision Transformer scores 224x224 pixels alongside EXIF metadata checks and Error Level Analysis (ELA q=90).',
      tag: 'VIT + ELA',
      icon: Cpu,
    },
    {
      step: '04',
      title: 'Explain Focus',
      desc: 'Grad-CAM projects 14x14 ViT patch attention onto 5 facial zones and saves the report in SQLite for PDF export.',
      tag: 'GRAD-CAM',
      icon: Eye,
    },
  ]

  return (
    <section id="how-it-works" className="bg-onyx text-chalk py-16 sm:py-24">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
        {/* Section Header */}
        <div className="max-w-3xl">
          <div className="font-mono text-xs font-bold text-chalk/70 mb-2">
            How It Works · Four-Step Pipeline
          </div>
          <h2 className="font-heading font-extrabold text-3xl sm:text-5xl tracking-tight text-chalk">
            <FoldText
              text="Four checks. Clear signals."
              foldStyle="paper"
              splitBy="char"
              hinge="top"
              trigger="scroll"
              foldAngle={92}
              duration={0.65}
              stagger={0.045}
              staggerFrom="start"
              ease="power3.out"
              loopDelay={1.4}
              hoverRefold={true}
              refoldRadius={140}
              refoldAngle={45}
              perspective={700}
              creaseShading={0.55}
              fontWeight={800}
              color="#F2F1EE"
            />
          </h2>
          <p className="font-mono text-xs sm:text-sm text-chalk/80 mt-3 leading-relaxed">
            Every uploaded image passes through four deterministic stages from upload to Grad-CAM heatmap.
          </p>
        </div>

        {/* Four Checks Cards (No harsh dividers) */}
        <div className="space-y-3">
          {steps.map((item) => {
            const IconComponent = item.icon
            return (
              <div
                key={item.step}
                className="bg-chalk/5 border border-chalk/10 rounded-xl p-5 sm:p-6 transition-colors hover:border-violet/40 hover:bg-chalk/10"
              >
                <div className="grid grid-cols-1 md:grid-cols-12 gap-4 md:gap-8 items-center">
                  <div className="md:col-span-5 flex items-center gap-4 sm:gap-5">
                    <span className="font-mono text-sm font-bold text-violet w-7 shrink-0">
                      {item.step}
                    </span>
                    <div className="w-10 h-10 border border-chalk/20 bg-chalk/10 flex items-center justify-center shrink-0 rounded-lg">
                      <IconComponent className="w-5 h-5 text-chalk stroke-[2]" />
                    </div>
                    <h3 className="font-heading font-bold text-lg sm:text-xl text-chalk tracking-tight">
                      {item.title}
                    </h3>
                  </div>

                  <div className="md:col-span-5">
                    <p className="font-mono text-xs sm:text-sm text-chalk/80 leading-relaxed">
                      {item.desc}
                    </p>
                  </div>

                  <div className="md:col-span-2 flex md:justify-end">
                    <span className="inline-block px-3 py-1 font-mono text-[11px] font-bold tracking-wider text-chalk bg-chalk/10 border border-chalk/20 rounded-md">
                      {item.tag}
                    </span>
                  </div>
                </div>
              </div>
            )
          })}
        </div>

        {/* Embedded End-to-End Inference Flow Diagram */}
        <div aria-label="Pipeline architecture diagram" className="bg-onyx text-chalk border border-chalk/20 rounded-xl p-5 sm:p-7 shadow-panel">
          <div className="font-mono text-xs font-bold text-chalk mb-4">
            End-to-End Inference Flow
          </div>
          {/* Compact mobile stack */}
          <div className="sm:hidden space-y-2 font-mono text-xs">
            {[
              '1. Upload (EXIF + 1024px)',
              '2. MTCNN (+20% Face Crop)',
              '3. ViT + Audit (224px, ELA, EXIF)',
              '4. Score (0-100%, 50% cut)',
              '5. Grad-CAM (5-Region Heatmap)',
            ].map((label) => (
              <div key={label} className="px-3 py-2 rounded bg-chalk/10 text-chalk border border-chalk/20 font-semibold">
                {label}
              </div>
            ))}
          </div>
          {/* Desktop horizontal SVG diagram */}
          <div className="hidden sm:block w-full overflow-x-auto">
            <svg
              viewBox="0 0 880 150"
              className="w-full h-auto"
              role="img"
              aria-label="Diagram showing 5 stages: Upload, MTCNN Face Crop, ViT plus ELA and EXIF, Probability Score, and Grad-CAM Heatmap"
            >
              <line x1="150" y1="68" x2="188" y2="68" stroke="#F2F1EE" strokeWidth="2" strokeOpacity="0.6" />
              <polygon points="188,63 198,68 188,73" fill="#F2F1EE" />
              <line x1="330" y1="68" x2="368" y2="68" stroke="#F2F1EE" strokeWidth="2" strokeOpacity="0.6" />
              <polygon points="368,63 378,68 368,73" fill="#F2F1EE" />
              <line x1="510" y1="68" x2="548" y2="68" stroke="#F2F1EE" strokeWidth="2" strokeOpacity="0.6" />
              <polygon points="548,63 558,68 548,73" fill="#F2F1EE" />
              <line x1="690" y1="68" x2="728" y2="68" stroke="#F2F1EE" strokeWidth="2" strokeOpacity="0.6" />
              <polygon points="728,63 738,68 728,73" fill="#F2F1EE" />

              {[
                { x: 18, t1: '1. Upload', t2: 'EXIF + 1024px' },
                { x: 198, t1: '2. MTCNN', t2: '+20% Face Crop' },
                { x: 378, t1: '3. ViT + Audit', t2: '224px, ELA, EXIF' },
                { x: 558, t1: '4. Score', t2: '0-100% (50% cut)' },
                { x: 738, t1: '5. Grad-CAM', t2: '5-Region Heatmap' },
              ].map((node) => (
                <g key={node.t1}>
                  <rect
                    x={node.x}
                    y="28"
                    width="132"
                    height="80"
                    rx="8"
                    fill="#121214"
                    stroke="#F2F1EE"
                    strokeOpacity="0.35"
                    strokeWidth="1.5"
                  />
                  <text
                    x={node.x + 66}
                    y="62"
                    textAnchor="middle"
                    fill="#F2F1EE"
                    fontSize="13"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {node.t1}
                  </text>
                  <text
                    x={node.x + 66}
                    y="84"
                    textAnchor="middle"
                    fill="#F2F1EE"
                    fillOpacity="0.7"
                    fontSize="10.5"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {node.t2}
                  </text>
                </g>
              ))}
            </svg>
          </div>
        </div>

        {/* What the score means */}
        <div className="max-w-3xl mx-auto">
          <div className="bg-chalk/5 border border-chalk/15 rounded-xl p-6 shadow-panel space-y-3">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-lg bg-violet/15 border border-violet/30 text-violet flex items-center justify-center">
                <Scale className="w-5 h-5 stroke-[2]" />
              </div>
              <h3 className="font-heading font-bold text-xl text-chalk">
                What the score means
              </h3>
            </div>
            <p className="text-sm text-chalk/90 leading-relaxed font-mono">
              The output percentage (<code className="font-mono text-xs bg-chalk/10 text-chalk px-1.5 py-0.5 rounded">fake_probability</code>) is a <strong>statistical probability</strong>, not cryptographic or legal proof.
            </p>
            <p className="text-sm text-chalk/90 leading-relaxed font-mono">
              Scores at or above <strong>50%</strong> map to <span className="font-bold underline decoration-violet decoration-2">Likely Fake</span> and below <strong>50%</strong> map to <span className="font-bold">Likely Real</span>. Never treat a single automated score as standalone proof of manipulation.
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
