import React, { useState } from 'react'
import { ChevronDown, ArrowRight } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import LiquidButton from './ui/liquid-button'
import FoldText from './FoldText'

const FAQ_ITEMS = [
  {
    q: 'How does it work?',
    a: 'When you upload an image on the Detect page, the backend corrects EXIF orientation, detects human faces with MTCNN (cropping with a +20% margin if the face covers 55% or less of the frame), classifies the 224x224 pixels using a Vision Transformer, checks EXIF headers and JPEG Error Level Analysis (ELA), and generates a Grad-CAM attention heatmap.',
  },
  {
    q: 'How accurate is it?',
    a: 'On our internal test split of diverse real and synthetic portraits, the Vision Transformer model achieves 94% accuracy. Performance may decrease on low-resolution inputs, heavy compression, or unseen generation techniques.',
  },
  {
    q: 'Is the result proof?',
    a: 'No. The detector outputs statistical probabilities, not cryptographic or legal proof. Results should be treated as diagnostic indicators and paired with human review.',
  },
  {
    q: 'Which images work best?',
    a: 'Clear, well-lit portraits showing a single face with minimal motion blur work best. Both direct face crops and wider portrait shots are supported.',
  },
  {
    q: 'Are my images stored?',
    a: 'Raw image bytes are processed entirely in memory. Diagnostic metadata (such as predicted score, bounding boxes, and timestamp) is stored in a local SQLite database for your history view. No third-party cloud services receive your photos.',
  },
  {
    q: 'Does it work on phone photos and videos?',
    a: 'Yes for phone photos: the pipeline automatically reads EXIF orientation tags so photos taken in portrait mode are correctly oriented before analysis. Video analysis is currently in research and not yet enabled in this release.',
  },
  {
    q: 'Which file types and sizes are supported?',
    a: 'We accept JPEG, PNG, and WEBP formats up to 10 MB in file size. Images wider than 1024 pixels are proportionally scaled for inference efficiency.',
  },
  {
    q: 'Who built this?',
    a: 'FakeLens is an open face forensics project pairing modern Vision Transformers with transparent explainability tools (Grad-CAM and ELA) to make deepfake screening accessible and inspectable.',
  },
]

export default function FAQSection() {
  const [openIndex, setOpenIndex] = useState(0)
  const navigate = useNavigate()

  return (
    <section id="faq" className="bg-onyx text-chalk py-16 sm:py-24">
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="mb-10 sm:mb-12">
          <h2 className="font-heading font-extrabold text-3xl sm:text-5xl tracking-tight text-chalk">
            <FoldText
              text="Frequently Asked Questions"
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
            What the detector measures, what it stores, and where current accuracy limits sit.
          </p>
        </div>

        {/* Clean Accordion Cards (No harsh dividers slicing the screen) */}
        <div className="space-y-3">
          {FAQ_ITEMS.map((item, idx) => {
            const isOpen = openIndex === idx
            const panelId = `faq-panel-${idx}`
            const btnId = `faq-btn-${idx}`
            return (
              <div
                key={item.q}
                className={`rounded-xl border transition-colors ${
                  isOpen
                    ? 'bg-chalk/10 border-chalk/25 shadow-panel'
                    : 'bg-chalk/5 border-chalk/10 hover:border-chalk/20'
                }`}
              >
                <button
                  id={btnId}
                  type="button"
                  aria-expanded={isOpen}
                  aria-controls={panelId}
                  onClick={() => setOpenIndex(isOpen ? -1 : idx)}
                  className="w-full py-4 sm:py-5 px-5 sm:px-6 flex items-center justify-between gap-4 text-left font-heading font-bold text-base sm:text-lg text-chalk transition-colors focus-ring rounded-xl"
                >
                  <span>{item.q}</span>
                  <div
                    className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 border transition-all duration-200 ${
                      isOpen
                        ? 'bg-violet text-chalk border-violet shadow-violet-glow'
                        : 'bg-chalk/10 text-chalk/70 border-chalk/15'
                    }`}
                  >
                    <ChevronDown
                      className={`w-4 h-4 stroke-[2.5] transition-transform duration-200 ${
                        isOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </div>
                </button>

                {isOpen && (
                  <div
                    id={panelId}
                    role="region"
                    aria-labelledby={btnId}
                    className="px-5 sm:px-6 pb-5 pt-1 text-chalk/80 font-mono text-xs sm:text-sm leading-relaxed border-t border-chalk/10"
                  >
                    {item.a}
                  </div>
                )}
              </div>
            )
          })}
        </div>

        {/* Closing CTA Card */}
        <div className="mt-14 bg-chalk/5 border border-chalk/15 rounded-xl p-6 sm:p-8 shadow-panel flex flex-col sm:flex-row items-start sm:items-center justify-between gap-6">
          <div>
            <h3 className="font-heading font-extrabold text-2xl text-chalk">
              Ready to inspect a portrait?
            </h3>
            <p className="font-mono text-xs text-chalk/80 mt-1">
              Upload a JPG, PNG, or WEBP image on the Detect page for a full Grad-CAM &amp; ELA report.
            </p>
          </div>
          <LiquidButton
            type="button"
            size="default"
            onClick={() => navigate('/detect')}
            fillColor="#6236E0"
            textColor="#F2F1EE"
            activeTextColor="#F2F1EE"
            borderColor="#7B4DFF"
            className="!bg-violet hover:!bg-violet-dark text-chalk font-mono text-xs sm:text-sm font-bold border border-violet shadow-violet-glow shrink-0"
          >
            <span>Open Detector</span>
            <ArrowRight className="w-4 h-4 stroke-[2.5]" />
          </LiquidButton>
        </div>
      </div>
    </section>
  )
}
