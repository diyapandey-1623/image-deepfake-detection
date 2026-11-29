import React, { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, BookOpen } from 'lucide-react'
import Particles from './Particles'
import HeroFaceVisual from './HeroFaceVisual'
import { LiquidButton } from './ui/liquid-button'

function StaticFallbackDots() {
  return (
    <div aria-hidden="true" className="pointer-events-none absolute inset-0 overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_72%_44%,rgba(123,77,255,0.18)_0%,rgba(18,18,20,0.25)_42%,transparent_72%)]" />
      <div className="absolute inset-0 opacity-25 bg-[radial-gradient(#F2F1EE_1px,transparent_1px)] [background-size:28px_28px]" />
    </div>
  )
}

export default function Hero() {
  const navigate = useNavigate()
  const sectionRef = useRef(null)
  const visualRef = useRef(null)

  const [hovered, setHovered] = useState(false)
  const [heroVisible, setHeroVisible] = useState(true)
  const [isMobile, setIsMobile] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth < 768 : false
  )
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(() =>
    typeof window !== 'undefined'
      ? window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
      : false
  )
  const [isTouchDevice, setIsTouchDevice] = useState(() =>
    typeof window !== 'undefined'
      ? window.matchMedia?.('(pointer: coarse)').matches || navigator.maxTouchPoints > 0
      : false
  )
  const [hasWebGL, setHasWebGL] = useState(true)

  useEffect(() => {
    try {
      const testCanvas = document.createElement('canvas')
      const gl = testCanvas.getContext('webgl2') || testCanvas.getContext('webgl')
      setHasWebGL(Boolean(gl))
    } catch {
      setHasWebGL(false)
    }

    const mqMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    const mqPointer = window.matchMedia?.('(pointer: coarse)')
    const onMotionChange = (e) => setPrefersReducedMotion(e.matches)
    const onPointerChange = () =>
      setIsTouchDevice(Boolean(mqPointer?.matches) || navigator.maxTouchPoints > 0)
    const onResize = () => setIsMobile(window.innerWidth < 768)

    mqMotion?.addEventListener?.('change', onMotionChange)
    mqPointer?.addEventListener?.('change', onPointerChange)
    window.addEventListener('resize', onResize, { passive: true })

    const observer = new IntersectionObserver(
      (entries) => {
        const anyVisible = entries.some((entry) => entry.isIntersecting)
        setHeroVisible(anyVisible)
      },
      { threshold: 0.05 }
    )
    if (sectionRef.current) observer.observe(sectionRef.current)

    return () => {
      observer.disconnect()
      mqMotion?.removeEventListener?.('change', onMotionChange)
      mqPointer?.removeEventListener?.('change', onPointerChange)
      window.removeEventListener('resize', onResize)
    }
  }, [])

  const handleMouseMove = (event) => {
    if (isTouchDevice || prefersReducedMotion || !sectionRef.current) return
    const rect = sectionRef.current.getBoundingClientRect()
    const nx = ((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1
    const ny = -(((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1)
    visualRef.current?.setPointerNorm(nx, ny)
  }

  const handleMouseEnter = () => {
    if (isTouchDevice) return
    setHovered(true)
  }

  const handleMouseLeave = () => {
    setHovered(false)
    visualRef.current?.resetPointer()
  }

  const showParticles = hasWebGL && !prefersReducedMotion && heroVisible

  return (
    <section
      ref={sectionRef}
      onMouseMove={handleMouseMove}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      className="relative bg-onyx text-chalk pt-10 pb-20 sm:pt-14 sm:pb-28 overflow-hidden"
    >
      {/* Background Soft Electric Violet Atmosphere */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 bg-[radial-gradient(ellipse_at_75%_45%,rgba(123,77,255,0.16)_0%,rgba(18,18,20,0.30)_40%,transparent_72%)]"
      />

      {/* React Bits Particles Background Layer (z-0) */}
      <div className="pointer-events-none absolute inset-0 z-0">
        {showParticles ? (
          <Particles
            particleColors={['#F2F1EE']}
            particleCount={isMobile ? 85 : 200}
            particleSpread={10}
            speed={0.1}
            particleBaseSize={100}
            glow={0.5}
            twinkle={0.3}
            moveParticlesOnHover
            hoverEffect="parallax"
          />
        ) : (
          <StaticFallbackDots />
        )}
      </div>

      {/* Foreground Hero Content (z-10) */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-8 items-center">
          {/* Left Column: Headline, Description, Liquid CTA & Capabilities */}
          <div className="lg:col-span-6 space-y-6 sm:space-y-7">
            <div className="inline-flex items-center gap-2 px-3 py-1 bg-chalk/10 border border-chalk/20 text-chalk font-mono text-xs font-semibold tracking-wide rounded-sm shadow-[2px_2px_0px_#121214]">
              <span className="w-2 h-2 rounded-full bg-violet" />
              <span>Deepfake Detection · Vision Transformer Forensics</span>
            </div>

            <h1 className="font-heading font-extrabold text-5xl sm:text-6xl lg:text-7xl tracking-tight leading-[0.98] text-chalk">
              <span className="block">
                Faces can{' '}
                <span className="relative inline-block">
                  lie.
                  <span className="absolute left-0 top-1/2 -translate-y-1/2 w-full h-2 sm:h-3 bg-violet/80 -rotate-2 shadow-violet-glow" />
                </span>
              </span>
              <span className="block mt-2">
                Pixels leave{' '}
                <span className="inline-block bg-chalk text-onyx px-3 sm:px-4 py-0.5 rounded-sm border-2 border-chalk/40 shadow-[4px_4px_0px_#121214]">
                  clues.
                </span>
              </span>
            </h1>

            <p className="font-serif italic text-2xl sm:text-3xl text-chalk/90 max-w-xl leading-snug">
              We inspect facial crops, EXIF metadata, and Grad-CAM attention to estimate whether a portrait looks authentic or synthetic.
            </p>

            {/* Primary Electric Violet LiquidButton CTA + Smooth-scroll Link */}
            <div className="pt-2 flex flex-wrap items-center gap-5">
              <LiquidButton
                type="button"
                size="lg"
                onClick={() => navigate('/detect')}
                fillColor="#6236E0"
                textColor="#F2F1EE"
                activeTextColor="#F2F1EE"
                borderColor="#7B4DFF"
                className="!bg-violet hover:!bg-violet-dark text-chalk font-mono text-sm sm:text-base font-bold border border-violet shadow-violet-glow"
              >
                <span>Analyze an image</span>
                <ArrowRight className="w-4 h-4 stroke-[2.5]" />
              </LiquidButton>

              <a
                href="#how-it-works"
                className="inline-flex items-center gap-2 text-chalk hover:text-violet font-mono text-xs sm:text-sm font-bold underline decoration-violet decoration-2 underline-offset-8 transition-colors rounded px-1 py-1"
              >
                <BookOpen className="w-4 h-4 text-violet" />
                <span>How It Works</span>
              </a>
            </div>

            {/* Honest Capability Strip */}
            <div className="pt-4 flex flex-wrap items-center gap-6 text-xs font-mono text-chalk/80 border-t border-chalk/15">
              <div>
                <span className="text-violet font-bold">01/</span> MTCNN Face Crop
              </div>
              <div>
                <span className="text-violet font-bold">02/</span> Grad-CAM Heatmaps
              </div>
              <div>
                <span className="text-violet font-bold">03/</span> EXIF &amp; ELA Audit
              </div>
            </div>
          </div>

          {/* Right Column: Cutout Synthetic Face Visual + Floating Chips */}
          <div className="lg:col-span-6 flex justify-center lg:justify-end">
            <HeroFaceVisual
              ref={visualRef}
              hovered={hovered}
              prefersReducedMotion={prefersReducedMotion}
              isTouchDevice={isTouchDevice}
            />
          </div>
        </div>
      </div>

      {/* Seamless Fade into Onyx Section */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute bottom-0 left-0 right-0 z-10 h-14 sm:h-16 bg-gradient-to-b from-transparent to-onyx"
      />
    </section>
  )
}
