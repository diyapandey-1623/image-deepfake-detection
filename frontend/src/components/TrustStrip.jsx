import React from 'react'
import TextLoop from './TextLoop'

export default function TrustStrip() {
  return (
    <section className="bg-onyx py-2 sm:py-3 overflow-hidden select-none">
      <TextLoop
        text="FAKE CHECK / FACIAL FORENSICS / FAKE CHECK / VISION TRANSFORMER / FAKE CHECK / GRAD-CAM / FAKE CHECK / EXIF AUDIT"
        shape="line"
        speed={65}
        direction="forward"
        separator="/"
        curviness={0}
        tilt={0}
        fontSize={13}
        fontWeight={700}
        letterSpacing={1.5}
        uppercase
        ribbon
        ribbonColor="#6236E0"
        ribbonWidth={34}
        edgeFade={0.12}
        cross={false}
        crossAngle={16}
        draggable={false}
        scrollBoost={0}
        outline={false}
        pauseOnHover
      />
    </section>
  )
}
