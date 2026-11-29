import React, { useEffect, useImperativeHandle, useRef, forwardRef } from 'react'
import gsap from 'gsap'

const CHIPS = [
  {
    label: 'MTCNN crop +20%',
    posClass: 'top-3 left-0 sm:-left-4',
    outX: -14,
    outY: -10,
  },
  {
    label: 'ViT-Base analysis',
    posClass: 'top-10 right-0 sm:-right-5',
    outX: 16,
    outY: -8,
  },
  {
    label: 'EXIF & ELA check',
    posClass: 'bottom-20 left-0 sm:-left-5',
    outX: -16,
    outY: 10,
  },
  {
    label: 'Grad-CAM heatmap',
    posClass: 'bottom-14 right-0 sm:-right-4',
    outX: 14,
    outY: 12,
  },
]

const HeroFaceVisual = forwardRef(function HeroFaceVisual(
  { hovered, prefersReducedMotion, isTouchDevice },
  ref
) {
  const stageRef = useRef(null)
  const tiltRef = useRef(null)
  const floatRef = useRef(null)
  const scanLineRef = useRef(null)
  const meshGroupRef = useRef(null)
  const chipOrbitRefs = useRef([])
  const chipIdleRefs = useRef([])
  const scoreValueRef = useRef(null)
  const scoreTweenObj = useRef({ val: 0 })

  const tiltXTo = useRef(null)
  const tiltYTo = useRef(null)

  useImperativeHandle(
    ref,
    () => ({
      setPointerNorm(nx, ny) {
        if (prefersReducedMotion || isTouchDevice) return
        // Max ~8 deg tilt synchronized with hero mouse hover
        tiltYTo.current?.(nx * 8)
        tiltXTo.current?.(-ny * 8)
      },
      resetPointer() {
        tiltYTo.current?.(0)
        tiltXTo.current?.(0)
      },
    }),
    [prefersReducedMotion, isTouchDevice]
  )

  // Idle GSAP animations + quickTo tilt setup
  useEffect(() => {
    const ctx = gsap.context(() => {
      if (tiltRef.current && !prefersReducedMotion && !isTouchDevice) {
        gsap.set(tiltRef.current, { transformPerspective: 900 })
        tiltXTo.current = gsap.quickTo(tiltRef.current, 'rotationX', {
          duration: 0.45,
          ease: 'power3.out',
        })
        tiltYTo.current = gsap.quickTo(tiltRef.current, 'rotationY', {
          duration: 0.45,
          ease: 'power3.out',
        })
      }

      if (prefersReducedMotion) {
        if (scoreValueRef.current) scoreValueRef.current.textContent = '87%'
        return
      }

      // Gentle idle face float (transform only)
      if (floatRef.current) {
        gsap.to(floatRef.current, {
          y: -10,
          duration: 3.1,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
        })
      }

      // Subtle idle chip drift (transform only)
      chipIdleRefs.current.forEach((el, idx) => {
        if (!el) return
        gsap.to(el, {
          y: idx % 2 === 0 ? -6 : 6,
          x: idx < 2 ? 3 : -3,
          duration: 2.5 + idx * 0.45,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
        })
      })

      // Thin azure scan line sweeping vertically across the face (transform + opacity only)
      if (scanLineRef.current) {
        gsap.set(scanLineRef.current, { y: -135, opacity: 0 })
        const scanTl = gsap.timeline({ repeat: -1, repeatDelay: 1.6 })
        scanTl
          .to(scanLineRef.current, { opacity: 0.9, duration: 0.25, ease: 'power1.out' })
          .to(scanLineRef.current, { y: 120, duration: 2.2, ease: 'sine.inOut' }, '<')
          .to(scanLineRef.current, { opacity: 0, duration: 0.35, ease: 'power1.in' }, '-=0.35')
          .set(scanLineRef.current, { y: -135 })
      }
    }, stageRef)

    return () => ctx.revert()
  }, [prefersReducedMotion, isTouchDevice])

  // Hover choreography: draw face mesh, spring chips outward one by one, count up score
  useEffect(() => {
    const meshPaths = meshGroupRef.current
      ? Array.from(meshGroupRef.current.querySelectorAll('.mesh-stroke'))
      : []

    if (prefersReducedMotion) {
      meshPaths.forEach((p) => {
        p.style.strokeDashoffset = '0'
        p.style.opacity = '0.55'
      })
      if (scoreValueRef.current) scoreValueRef.current.textContent = '87%'
      return
    }

    const orbitEls = chipOrbitRefs.current.filter(Boolean)

    if (hovered) {
      if (meshPaths.length) {
        gsap.to(meshPaths, {
          strokeDashoffset: 0,
          opacity: 0.88,
          duration: 0.7,
          stagger: 0.04,
          ease: 'power2.out',
          overwrite: 'auto',
        })
      }

      orbitEls.forEach((el, idx) => {
        const cfg = CHIPS[idx]
        gsap.to(el, {
          x: cfg.outX,
          y: cfg.outY,
          scale: 1.05,
          duration: 0.55,
          delay: idx * 0.055,
          ease: 'back.out(1.7)',
          overwrite: 'auto',
        })
      })

      gsap.killTweensOf(scoreTweenObj.current)
      scoreTweenObj.current.val = 0
      gsap.to(scoreTweenObj.current, {
        val: 87,
        duration: 0.85,
        ease: 'power2.out',
        onUpdate: () => {
          if (scoreValueRef.current) {
            scoreValueRef.current.textContent = `${Math.round(scoreTweenObj.current.val)}%`
          }
        },
      })
    } else {
      if (meshPaths.length) {
        gsap.to(meshPaths, {
          strokeDashoffset: 0.65,
          opacity: 0.22,
          duration: 0.55,
          ease: 'power2.out',
          overwrite: 'auto',
        })
      }

      gsap.to(orbitEls, {
        x: 0,
        y: 0,
        scale: 1,
        duration: 0.5,
        stagger: 0.03,
        ease: 'power2.out',
        overwrite: 'auto',
      })

      gsap.killTweensOf(scoreTweenObj.current)
      gsap.to(scoreTweenObj.current, {
        val: 0,
        duration: 0.45,
        ease: 'power2.out',
        onUpdate: () => {
          if (scoreValueRef.current) {
            scoreValueRef.current.textContent = `${Math.round(scoreTweenObj.current.val)}%`
          }
        },
      })
    }
  }, [hovered, prefersReducedMotion])

  return (
    <div
      ref={stageRef}
      className="relative w-full max-w-[330px] sm:max-w-[430px] lg:max-w-[480px] mx-auto flex flex-col items-center select-none"
    >
      {/* Ambient Azure Rim Light Glow Behind Silhouette (No card/box) */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[310px] h-[310px] sm:w-[400px] sm:h-[400px] rounded-full bg-violet/20 blur-[72px]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[210px] h-[250px] sm:w-[270px] sm:h-[310px] rounded-full bg-[radial-gradient(circle,rgba(123,77,255,0.34)_0%,rgba(18,18,20,0.25)_52%,transparent_75%)] blur-xl"
      />

      {/* Tilt & Float Container */}
      <div ref={tiltRef} className="relative z-10 w-full flex justify-center will-change-transform">
        <div
          ref={floatRef}
          className="relative w-[260px] sm:w-[340px] lg:w-[375px] aspect-square flex items-center justify-center will-change-transform"
        >
          {/* Transparent-background Synthetic Portrait Cutout */}
          <img
            src="/hero/face-cutout.webp"
            alt="Synthetic portrait bust with violet rim lighting and overlaid facial landmark mesh"
            width={600}
            height={600}
            className="w-full h-full object-contain pointer-events-none drop-shadow-[0_0_24px_rgba(123,77,255,0.30)]"
          />

          {/* Clean Facial Mesh SVG Overlay (draws itself on hover) */}
          <svg
            ref={meshGroupRef}
            viewBox="0 0 600 600"
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 w-full h-full"
            fill="none"
          >
            {/* MTCNN +20% Crop Corner Brackets */}
            <path
              d="M 145 95 L 145 65 L 185 65"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="2.2"
              opacity="0.35"
            />
            <path
              d="M 415 65 L 455 65 L 455 95"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="2.2"
              opacity="0.35"
            />
            <path
              d="M 145 435 L 145 465 L 185 465"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="2.2"
              opacity="0.35"
            />
            <path
              d="M 415 465 L 455 465 L 455 435"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="2.2"
              opacity="0.35"
            />

            {/* Jawline + Temple Symmetrical Contour */}
            <path
              d="M 185 215 L 188 308 L 222 396 L 300 434 L 378 396 L 412 308 L 415 215"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="1.8"
              opacity="0.28"
            />
            {/* Cheekbone + Nose Bridge + Periorbital Mesh */}
            <path
              d="M 205 228 L 252 214 L 300 226 L 348 214 L 395 228"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="1.5"
              opacity="0.28"
            />
            <path
              d="M 300 185 L 300 322 L 266 364 L 334 364 L 300 322"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#F2F1EE"
              strokeWidth="1.4"
              opacity="0.25"
            />
            <path
              d="M 222 246 L 266 246 L 246 318 L 300 356 L 354 318 L 334 246 L 378 246"
              pathLength="1"
              strokeDasharray="1"
              strokeDashoffset="0.65"
              className="mesh-stroke"
              stroke="#7B4DFF"
              strokeWidth="1.5"
              opacity="0.28"
            />
          </svg>

          {/* Sweeping Thin Violet Scan Line */}
          {!prefersReducedMotion && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-8 top-1/2 -translate-y-1/2 flex justify-center overflow-visible"
            >
              <div
                ref={scanLineRef}
                className="w-full h-[2px] bg-gradient-to-r from-transparent via-violet to-transparent shadow-[0_0_16px_3px_rgba(123,77,255,0.75)] will-change-transform"
              />
            </div>
          )}
        </div>
      </div>

      {/* 4 Small Floating Real-Pipeline Chips */}
      {CHIPS.map((chip, idx) => (
        <div
          key={chip.label}
          className={`pointer-events-none absolute z-20 ${chip.posClass}`}
        >
          <div
            ref={(el) => {
              chipOrbitRefs.current[idx] = el
            }}
            className="will-change-transform"
          >
            <div
              ref={(el) => {
                chipIdleRefs.current[idx] = el
              }}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-onyx/90 backdrop-blur-md border border-chalk/15 text-chalk font-mono text-[11px] font-medium shadow-panel whitespace-nowrap will-change-transform"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-violet shrink-0" />
              <span>{chip.label}</span>
            </div>
          </div>
        </div>
      ))}

      {/* Subtle Label & Hover Sample Score Readout (No Box/Card) */}
      <div className="relative z-20 mt-2 flex items-center gap-2 font-mono text-xs text-chalk/80">
        <span className="uppercase tracking-wider text-chalk/70">Illustrative example</span>
        <span aria-hidden="true" className="text-chalk/35">·</span>
        <span className="inline-flex items-center gap-1.5 text-chalk font-semibold tabular-nums">
          <span className="w-1.5 h-1.5 rounded-full bg-violet shrink-0" />
          <span>
            Sample score <span ref={scoreValueRef}>0%</span>
          </span>
        </span>
      </div>
    </div>
  )
})

export default HeroFaceVisual
