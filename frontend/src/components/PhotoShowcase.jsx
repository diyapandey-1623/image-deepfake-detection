import React, { useEffect, useRef, useState } from 'react'
import BounceCards from './BounceCards'
import SplashCursor from './SplashCursor'

const SHOWCASE_IMAGES = [
  {
    src: '/showcase/portrait-authentic.jpg',
    alt: 'Daylight studio portrait illustrating natural skin pore texture and lighting',
    caption: 'Natural skin',
  },
  {
    src: '/showcase/face-mesh.jpg',
    alt: 'Geometric facial landmark mesh illustration showing key points mapped for cropping',
    caption: 'Landmark mesh',
  },
  {
    src: '/showcase/synthetic-study.jpg',
    alt: 'Synthetic digital portrait showing smooth skin and jawline mesh overlay',
    caption: 'Synthetic cue',
  },
  {
    src: '/showcase/gradcam-heatmap.jpg',
    alt: 'Grad-CAM attention heatmap highlighting midface and periorbital focus regions',
    caption: 'Grad-CAM map',
  },
  {
    src: '/showcase/frequency-audit.jpg',
    alt: 'Forensic pixel grid and 2D frequency spectrum visualization',
    caption: 'Pixel & ELA',
  },
  {
    src: '/showcase/forensic-lab.jpg',
    alt: 'Forensic analyst reviewing facial landmark telemetry on a detection workstation monitor',
    caption: 'Forensic lab',
  },
  {
    src: '/showcase/crop-margin.jpg',
    alt: 'Close-up portrait study inside a dotted +20% facial crop bounding box',
    caption: 'Crop margin',
  },
  {
    src: '/showcase/skin-texture.jpg',
    alt: 'Split cheek macro study contrasting synthetic smooth skin against authentic pore micro-texture',
    caption: 'Pore split',
  },
]

export default function PhotoShowcase() {
  const hostRef = useRef(null)
  const [scale, setScale] = useState(1)

  useEffect(() => {
    const el = hostRef.current
    if (!el) return
    const updateScale = () => {
      const avail = el.clientWidth
      const next = Math.min(1, Math.max(0.34, avail / 1080))
      setScale(next)
    }
    updateScale()
    const observer = new ResizeObserver(updateScale)
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  return (
    <section id="showcase" className="relative bg-onyx text-chalk py-12 sm:py-16 overflow-hidden">
      <SplashCursor
        contained
        rainbow={false}
        colors={['#F2F1EE']}
        intensity={0.35}
        opacityScale={0.18}
        size={1}
        force={1}
        swirl={3}
        trail={1}
        clickSplash
        shading={0.35}
        zIndex={0}
      />
      <div className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 space-y-9">
        {/* Centered Section Header */}
        <div className="max-w-2xl mx-auto text-center">
          <div className="inline-block px-3 py-1 bg-chalk/10 border border-chalk/20 text-chalk font-mono text-xs font-semibold tracking-wide rounded-sm mb-2.5">
            Visual Inspection · Real vs. Synthetic
          </div>
          <h2 className="font-heading font-extrabold text-2xl sm:text-4xl tracking-tight text-chalk">
            Comparing authentic skin against synthetic patterns.
          </h2>
          <p className="font-mono text-xs sm:text-sm text-chalk/80 mt-2.5 max-w-xl mx-auto leading-relaxed">
            Our Vision Transformer evaluates localized 224&times;224 patches across the face, while Grad-CAM visualizes which anatomical regions contributed most to the probability score.
          </p>
        </div>

        {/* Vertically Stacked Comparison Visual + BounceCards */}
        <div className="flex flex-col items-center gap-10">
          {/* Side-by-side Humanized Photo Comparison Card */}
          <div className="w-full">
            <div className="w-full max-w-3xl mx-auto bg-onyx text-chalk border border-chalk/15 rounded-xl p-4 sm:p-5 shadow-panel">
              <div className="flex items-center justify-between border-b border-chalk/15 pb-2.5 mb-4">
                <span className="font-mono text-xs font-bold text-chalk">
                  Authentic vs. Manipulated Overlay
                </span>
                <span className="font-mono text-[10px] font-semibold px-2 py-0.5 bg-chalk/10 border border-chalk/20 text-chalk rounded-sm">
                  Illustrative example
                </span>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 sm:gap-5">
                {/* Left: Authentic Portrait with thin violet glowing border */}
                <div className="bg-chalk/5 border border-chalk/15 rounded-lg p-3.5 flex flex-col">
                  <div className="flex items-center justify-between mb-2.5">
                    <span className="font-mono text-xs font-bold text-chalk">Authentic</span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-chalk/10 text-chalk border border-chalk/20">
                      Low focus
                    </span>
                  </div>
                  <div className="relative h-52 sm:h-60 rounded-md overflow-hidden border border-violet shadow-violet-glow bg-onyx">
                    <img
                      src="/showcase/authentic-human.jpg"
                      alt="Close-up natural human portrait showing authentic skin pores, freckles, eyelashes, and asymmetrical brows"
                      className="w-full h-full object-cover object-[50%_38%]"
                    />
                  </div>
                  <p className="text-[11px] font-mono text-chalk/70 mt-2.5 leading-snug">
                    Natural skin pore texture, fine facial hairs, and organic micro-features without synthetic smoothing.
                  </p>
                </div>

                {/* Right: Manipulated Portrait with thin violet glowing border */}
                <div className="bg-chalk/5 border border-chalk/15 rounded-lg p-3.5 flex flex-col">
                  <div className="flex items-center justify-between mb-2.5">
                    <span className="font-mono text-xs font-bold text-chalk">Manipulated</span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-violet text-chalk font-bold border border-violet shadow-violet-glow">
                      High focus
                    </span>
                  </div>
                  <div className="relative h-52 sm:h-60 rounded-md overflow-hidden border border-violet shadow-violet-glow bg-onyx">
                    <img
                      src="/showcase/manipulated-human.jpg"
                      alt="Humanized portrait under forensic inspection showing smoothed cheek skin and subtle activation over nose bridge and jawline"
                      className="w-full h-full object-cover object-[50%_38%]"
                    />
                  </div>
                  <p className="text-[11px] font-mono text-chalk/70 mt-2.5 leading-snug">
                    Over-smoothed skin texture with concentrated activation along nose bridge and jawline seams.
                  </p>
                </div>
              </div>

              <p className="text-[11px] font-mono text-chalk/60 mt-3.5 pt-2.5 border-t border-chalk/15 text-center">
                Illustrative comparison contrasting natural unretouched human skin against smoothed synthetic blending and Grad-CAM focus zones.
              </p>
            </div>
          </div>

          {/* 8 Enlarged Local Showcase Photos with Thin Violet Border & Glow */}
          <div className="w-full flex flex-col items-center">
            <div
              ref={hostRef}
              className="w-full flex justify-center overflow-visible"
              style={{ height: `${Math.round(290 * scale)}px` }}
            >
              <div
                style={{
                  width: 1060,
                  height: 280,
                  transform: `scale(${scale})`,
                  transformOrigin: 'top center',
                }}
              >
                <BounceCards
                  images={SHOWCASE_IMAGES}
                  containerWidth={1060}
                  containerHeight={280}
                  cardSize={192}
                  spread={122}
                  rotation={5}
                  arc={0}
                  pushDistance={95}
                  hoverScale={1.08}
                  bounciness={0.6}
                  animationDelay={0.5}
                  animationStagger={0.05}
                  borderWidth={1}
                  borderColor="rgba(123, 77, 255, 0.45)"
                  radius={8}
                  shadow
                  enableHover
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
