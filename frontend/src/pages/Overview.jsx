import React, { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import Navbar from '../components/Navbar'
import Hero from '../components/Hero'
import TrustStrip from '../components/TrustStrip'
import PhotoShowcase from '../components/PhotoShowcase'
import ChecksList from '../components/ChecksList'
import UseCasesSection from '../components/UseCasesSection'
import FAQSection from '../components/FAQSection'
import Footer from '../components/Footer'

export default function Overview() {
  const { hash } = useLocation()

  useEffect(() => {
    if (!hash) return
    const el = document.getElementById(hash.slice(1))
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' })
    }
  }, [hash])

  return (
    <div className="min-h-screen bg-onyx text-chalk flex flex-col justify-between selection:bg-violet selection:text-chalk">
      <Navbar />

      <main className="flex-1 w-full">
        {/* 1. Hero */}
        <Hero />

        {/* 2. Trust Strip */}
        <TrustStrip />

        {/* 3. Photo Showcase */}
        <PhotoShowcase />

        {/* 4. Four-step pipeline */}
        <ChecksList />

        {/* 5. Practical Use Cases Band */}
        <UseCasesSection />

        {/* 6. FAQ Accordion & Closing CTA */}
        <FAQSection />
      </main>

      {/* 7. Footer */}
      <Footer />
    </div>
  )
}
