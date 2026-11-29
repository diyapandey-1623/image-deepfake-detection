import React from 'react'
import { Newspaper, UserCheck, ShieldAlert } from 'lucide-react'
import FoldText from './FoldText'

const USE_CASES = [
  {
    icon: Newspaper,
    kicker: 'Media & Publishing',
    title: 'Pre-Publishing Editorial Review',
    desc: 'Screen contributor portraits and press photos before publication. Cross-checks camera EXIF signatures against neural texture cues.',
    badge: 'EXIF + ViT',
  },
  {
    icon: UserCheck,
    kicker: 'Identity & Trust',
    title: 'Profile & Avatar Integrity',
    desc: 'Detect synthetic or AI-generated headshots during account onboarding. Locates facial landmark boundaries to detect generator blending seams.',
    badge: 'MTCNN + Patches',
  },
  {
    icon: ShieldAlert,
    kicker: 'Security Auditing',
    title: 'Forensic Moderation Triage',
    desc: 'First-line triage for reported images. Generates inspectable Grad-CAM heatmaps and PDF records for human analyst escalation.',
    badge: 'Grad-CAM + PDF',
  },
]

export default function UseCasesSection() {
  return (
    <section id="use-cases" className="bg-onyx text-chalk py-16 sm:py-24">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-12">
        <div className="max-w-3xl">
          <div className="font-mono text-xs font-bold text-chalk/70 mb-2">
            Practical Applications · Real-World Forensics
          </div>
          <h2 className="font-heading font-extrabold text-3xl sm:text-5xl tracking-tight text-chalk">
            <FoldText
              text="Built for honest forensic screening."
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
            Where automated facial patch analysis, EXIF audit, and Grad-CAM explainability provide actionable verification cues.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {USE_CASES.map((item) => {
            const Icon = item.icon
            return (
              <div
                key={item.title}
                className="h-full bg-chalk/5 border border-chalk/10 rounded-xl p-6 flex flex-col justify-between hover:border-violet/40 hover:bg-chalk/10 transition-colors shadow-panel"
              >
                <div className="space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="w-10 h-10 rounded-lg bg-violet/15 border border-violet/30 text-violet flex items-center justify-center">
                      <Icon className="w-5 h-5 stroke-[2]" />
                    </div>
                    <span className="font-mono text-[11px] font-bold px-2 py-0.5 rounded bg-chalk/10 text-chalk border border-chalk/20">
                      {item.badge}
                    </span>
                  </div>

                  <div>
                    <div className="font-mono text-[11px] font-bold text-violet uppercase tracking-wider mb-1">
                      {item.kicker}
                    </div>
                    <h3 className="font-heading font-bold text-lg text-chalk tracking-tight">
                      {item.title}
                    </h3>
                  </div>

                  <p className="font-mono text-xs text-chalk/80 leading-relaxed">
                    {item.desc}
                  </p>
                </div>

                <div className="pt-4 mt-4 border-t border-chalk/10 text-[11px] font-mono text-chalk/60 flex items-center gap-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-violet" />
                  <span>Outputs statistical probability + visual explanation</span>
                </div>
              </div>
            )
          })}
        </div>
      </div>
    </section>
  )
}
