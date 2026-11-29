import React from 'react'
import { Link } from 'react-router-dom'
import { Cpu, Layers, ShieldCheck, ArrowRight, UserCheck } from 'lucide-react'
import { LinkedInIcon, GitHubIcon } from '../components/SocialIcons'

const TECH_STACK = [
  {
    group: 'Frontend & Motion',
    icon: Layers,
    items: ['React 18 + React Router', 'Vite + Tailwind CSS', 'GSAP + React Bits BounceCards', 'Lucide Icons'],
  },
  {
    group: 'Backend & Persistence',
    icon: ShieldCheck,
    items: ['FastAPI + Uvicorn', 'SQLite Audit Log (data/scans.db)', 'ReportLab PDF Export', 'Pillow EXIF & ELA'],
  },
  {
    group: 'ML & Explainability',
    icon: Cpu,
    items: ['PyTorch + Hugging Face ViT', 'MTCNN Face Localization', 'pytorch-grad-cam (5 Regions)', 'OpenCV Heatmap Rendering'],
  },
]

export default function AboutUs() {
  return (
    <div className="bg-onyx text-chalk min-h-screen py-16 sm:py-24">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 space-y-20 sm:space-y-24">
        {/* 1. Hero Section */}
        <section className="space-y-4 pt-2">
          <h1 className="font-heading font-extrabold text-4xl sm:text-6xl tracking-tight text-chalk">
            Explainable face forensics, built in the open.
          </h1>
          <p className="font-serif italic text-2xl text-chalk/90 max-w-2xl leading-snug">
            Turning black-box deepfake scores into inspectable probabilities, facial heatmaps, and honest uncertainty.
          </p>
        </section>

        {/* 2. Project Story */}
        <section className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-start">
            <div className="md:col-span-4">
              <div className="font-mono text-xs font-bold text-chalk/70 mb-2">
                01 · Project Story
              </div>
              <h2 className="font-heading font-extrabold text-2xl sm:text-3xl text-chalk tracking-tight">
                Why we built FakeLens.
              </h2>
            </div>
            <div className="md:col-span-8 bg-chalk/5 border border-chalk/15 rounded-xl p-6 sm:p-8 shadow-panel space-y-4 text-xs font-mono text-chalk/90 leading-relaxed max-w-2xl">
              <p>
                Synthetic portrait generators have made convincing fake faces easy to produce. Meanwhile, many online detectors output an opaque &ldquo;fake&rdquo; badge with zero explanation of what triggered the score.
              </p>
              <p>
                FakeLens pairs a Vision Transformer classifier with MTCNN face localization and Grad-CAM regional heatmaps. Error Level Analysis (ELA) and EXIF header auditing ensure anyone inspecting an image can examine attention zones alongside real-world limitations.
              </p>
            </div>
          </div>
        </section>

        {/* 3. Tech Stack */}
        <section className="space-y-6">
          <div>
            <div className="font-mono text-xs font-bold text-chalk/70 mb-2">
              02 · Tech Stack
            </div>
            <h2 className="font-heading font-extrabold text-2xl sm:text-3xl text-chalk tracking-tight">
              Tools powering the system.
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            {TECH_STACK.map((stack) => {
              const Icon = stack.icon
              return (
                <div
                  key={stack.group}
                  className="bg-chalk/5 border border-chalk/15 rounded-xl p-6 shadow-panel space-y-4 hover:border-chalk/30 transition-colors"
                >
                  <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-lg bg-violet/15 border border-violet/30 text-violet flex items-center justify-center">
                      <Icon className="w-5 h-5 stroke-[2]" />
                    </div>
                    <h3 className="font-heading font-bold text-lg text-chalk">
                      {stack.group}
                    </h3>
                  </div>
                  <ul className="space-y-2 font-mono text-xs text-chalk/80">
                    {stack.items.map((item) => (
                      <li key={item} className="flex items-center">
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )
            })}
          </div>
        </section>

        {/* 4. Creator & Source Section */}
        <section className="bg-chalk/5 border border-chalk/15 rounded-xl p-6 sm:p-8 shadow-panel">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
            <div className="space-y-2 max-w-xl">
              <div className="inline-flex items-center gap-2 font-mono text-xs font-bold text-chalk/70 mb-2">
                <UserCheck className="w-4 h-4 stroke-[2] text-violet" />
                <span>03 · Creator &amp; Source</span>
              </div>
              <h2 className="font-heading font-extrabold text-2xl sm:text-3xl text-chalk tracking-tight">
                Open-source research &amp; engineering
              </h2>
              <p className="text-xs font-mono text-chalk/80 leading-relaxed max-w-2xl">
                Maintained as an open facial forensics project. Explore the training scripts, reproducibility guide, and full FastAPI + React codebase on GitHub or connect via LinkedIn.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 shrink-0">
              <a
                href="https://www.linkedin.com/in/fakelens-creator-placeholder"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 px-5 py-2.5 bg-violet text-chalk font-mono text-xs font-bold border-2 border-onyx shadow-violet-glow hover:bg-violet-dark transition-all rounded-md focus-ring"
              >
                <LinkedInIcon className="w-4 h-4" />
                <span>LinkedIn</span>
              </a>

              <a
                href="https://github.com/diyapandey-1623/image-deepfake-detection"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 px-5 py-2.5 bg-chalk/10 text-chalk font-mono text-xs font-bold border border-chalk/20 shadow-[3px_3px_0px_#121214] hover:bg-chalk/20 transition-colors rounded-md focus-ring"
              >
                <GitHubIcon className="w-4 h-4" />
                <span>GitHub Repo</span>
              </a>
            </div>
          </div>

          <div className="mt-8 pt-4 flex flex-wrap items-center justify-between gap-4 font-mono text-xs">
            <span className="text-chalk/70">
              Want to inspect a photo now?
            </span>
            <Link
              to="/detect"
              className="inline-flex items-center gap-1.5 font-bold text-violet hover:underline focus-ring rounded"
            >
              <span>Open Detect page</span>
              <ArrowRight className="w-3.5 h-3.5 stroke-[2.5]" />
            </Link>
          </div>
        </section>
      </div>
    </div>
  )
}
