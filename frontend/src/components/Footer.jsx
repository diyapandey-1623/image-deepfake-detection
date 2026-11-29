import React from 'react'
import { Link } from 'react-router-dom'
import { Check, Shield, Mail, ScanFace, ArrowUpRight } from 'lucide-react'
import { LinkedInIcon, GitHubIcon } from './SocialIcons'

const FOOTER_COLUMNS = [
  {
    heading: 'Detection',
    links: [
      { label: 'Overview', to: '/' },
      { label: 'Visual Showcase', to: '/#showcase' },
      { label: 'Use Cases', to: '/#use-cases' },
      { label: 'Grad-CAM Heatmaps', to: '/#how-it-works' },
      { label: 'ELA & EXIF Audit', to: '/#how-it-works' },
      { label: 'Scan History & PDF', to: '/history' },
    ],
    featured: { label: 'Live Face Detector', to: '/detect' },
  },
  {
    heading: 'Pipeline',
    links: [
      { label: '01 Upload & EXIF Fix', to: '/#how-it-works' },
      { label: '02 Face Localization', to: '/#how-it-works' },
      { label: '03 ViT Classification', to: '/#how-it-works' },
      { label: '04 Explainable Score', to: '/#how-it-works' },
      { label: 'Inference Diagram', to: '/#how-it-works' },
    ],
  },
  {
    heading: 'Transparency',
    links: [
      { label: 'Probability vs. Proof', to: '/#how-it-works' },
      { label: 'Accuracy Context', to: '/#faq' },
      { label: 'Phone Photo Caveats', to: '/#faq' },
      { label: 'Local Storage Policy', to: '/#faq' },
      { label: 'Frequently Asked FAQ', to: '/#faq' },
    ],
  },
  {
    heading: 'Project',
    links: [
      { label: 'About Us', to: '/about' },
      { label: 'Tech Stack', to: '/about' },
      { label: 'Creator & Source', to: '/about' },
      {
        label: 'GitHub Repository',
        href: 'https://github.com/diyapandey-1623/image-deepfake-detection',
      },
      {
        label: 'LinkedIn (Placeholder)',
        href: 'https://www.linkedin.com/in/fakelens-creator-placeholder',
      },
      {
        label: 'Contact Lab',
        href: 'mailto:contact@fakelens-forensics.example',
      },
    ],
  },
]

export default function Footer() {
  return (
    <footer className="bg-onyx text-chalk border-t border-chalk/15 pt-16 pb-12">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Top Multi-Column Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-8 pb-12 border-b border-chalk/15">
          {/* Left Brand & Contact Column */}
          <div className="lg:col-span-4 space-y-4">
            <Link
              to="/"
              className="inline-flex items-center gap-3 group focus-ring rounded-lg"
            >
              <div className="w-10 h-10 rounded-lg bg-chalk/10 border border-chalk/15 flex items-center justify-center">
                <Check className="w-5 h-5 text-violet" strokeWidth={2.5} />
              </div>
              <span className="font-heading font-extrabold text-2xl text-chalk tracking-tight">
                FakeLens
              </span>
            </Link>

            <div className="font-mono text-xs text-chalk/85 space-y-1 leading-relaxed">
              <div>Open Face Forensics Lab</div>
              <a
                href="mailto:contact@fakelens-forensics.example"
                className="inline-flex items-center gap-2 text-chalk hover:text-chalk/80 underline underline-offset-4 decoration-violet transition-colors duration-200 ease-out"
              >
                <Mail className="w-4 h-4 text-chalk shrink-0" strokeWidth={1.75} />
                <span>contact@fakelens-forensics.example</span>
              </a>
            </div>

            <p className="font-mono text-xs text-chalk/75 max-w-xs leading-relaxed">
              Facial forensics and synthetic portrait inspection powered by Vision Transformers, MTCNN, and Grad-CAM.
            </p>

            <div className="flex items-center gap-3 pt-1">
              <a
                href="https://www.linkedin.com/in/fakelens-creator-placeholder"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="LinkedIn profile (placeholder)"
                className="p-2 rounded-lg bg-chalk/10 border border-chalk/15 text-chalk hover:border-violet transition-colors duration-200 ease-out focus-ring"
              >
                <LinkedInIcon className="w-4 h-4" />
              </a>
              <a
                href="https://github.com/diyapandey-1623/image-deepfake-detection"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="GitHub repository"
                className="p-2 rounded-lg bg-chalk/10 border border-chalk/15 text-chalk hover:border-violet transition-colors duration-200 ease-out focus-ring"
              >
                <GitHubIcon className="w-4 h-4" />
              </a>
            </div>
          </div>

          {/* Right 4 Structured Link Columns */}
          <nav
            aria-label="Footer navigation"
            className="lg:col-span-8 grid grid-cols-2 sm:grid-cols-4 gap-8"
          >
            {FOOTER_COLUMNS.map((col) => (
              <div key={col.heading} className="space-y-4">
                <h3 className="font-heading font-bold text-sm text-chalk tracking-tight">
                  {col.heading}
                </h3>
                <ul className="space-y-2.5 font-mono text-xs">
                  {col.links.map((item) => (
                    <li key={item.label}>
                      {item.href ? (
                        <a
                          href={item.href}
                          target={item.href.startsWith('http') ? '_blank' : undefined}
                          rel={item.href.startsWith('http') ? 'noopener noreferrer' : undefined}
                          className="inline-flex items-center gap-1 text-chalk/80 hover:text-chalk underline-offset-4 hover:underline decoration-violet transition-colors duration-200 ease-out"
                        >
                          <span>{item.label}</span>
                          {item.href.startsWith('http') && (
                            <ArrowUpRight className="w-3.5 h-3.5 opacity-75 shrink-0" strokeWidth={1.75} />
                          )}
                        </a>
                      ) : (
                        <Link
                          to={item.to}
                          className="text-chalk/80 hover:text-chalk underline-offset-4 hover:underline decoration-violet transition-colors duration-200 ease-out"
                        >
                          {item.label}
                        </Link>
                      )}
                    </li>
                  ))}
                  {col.featured && (
                    <li className="pt-1">
                      <Link
                        to={col.featured.to}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet hover:bg-violet-dark text-chalk border border-violet font-semibold transition-colors duration-200 ease-out shadow-violet-glow focus-ring"
                      >
                        <ScanFace className="w-4 h-4 text-chalk shrink-0" strokeWidth={1.75} />
                        <span>{col.featured.label}</span>
                      </Link>
                    </li>
                  )}
                </ul>
              </div>
            ))}
          </nav>
        </div>

        {/* Bottom Legal & Ethical Notice Strip */}
        <div className="pt-8 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6 font-mono text-xs text-chalk/80">
          <div className="space-y-2">
            <div>
              &copy; {new Date().getFullYear()} FakeLens · Open Face Forensics. All rights reserved.
            </div>
            <div className="inline-flex items-center gap-2 font-semibold text-chalk">
              <Shield className="w-4 h-4 text-violet shrink-0" strokeWidth={1.75} />
              <span>Only analyze images you have the right to use.</span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs lg:justify-end">
            <span className="inline-flex items-center gap-2 px-3 py-1 rounded-lg bg-chalk/10 border border-chalk/15 text-chalk">
              <span className="w-2 h-2 rounded-full bg-violet shrink-0" />
              <span>Local SQLite · No Third-Party Upload</span>
            </span>
          </div>
        </div>
      </div>
    </footer>
  )
}
