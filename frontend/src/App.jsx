import React from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Navbar from './components/Navbar'
import Footer from './components/Footer'
import Overview from './pages/Overview'
import Home from './pages/Home'
import AboutUs from './pages/AboutUs'
import Result from './pages/Result'
import History from './pages/History'

// Shell wrapper for sub-pages inside the 3-color palette (Onyx Black / Chalk White / Electric Violet)
function PageLayout({ children, showFooter = true, className = 'bg-onyx text-chalk' }) {
  return (
    <div className={`min-h-screen flex flex-col justify-between selection:bg-violet selection:text-chalk ${className}`}>
      <Navbar />
      <main className="flex-1 w-full">
        {children}
      </main>
      {showFooter && <Footer />}
    </div>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        {/* 01 Overview */}
        <Route path="/" element={<Overview />} />

        {/* 02 Detect */}
        <Route
          path="/detect"
          element={
            <PageLayout>
              <Home />
            </PageLayout>
          }
        />

        {/* Legacy /how-it-works redirects smoothly to Overview's pipeline section */}
        <Route path="/how-it-works" element={<Navigate to="/#how-it-works" replace />} />

        {/* 03 History */}
        <Route
          path="/history"
          element={
            <PageLayout>
              <History />
            </PageLayout>
          }
        />

        {/* 04 About Us */}
        <Route
          path="/about"
          element={
            <PageLayout>
              <AboutUs />
            </PageLayout>
          }
        />

        {/* 05 Detailed Inspection Report View */}
        <Route
          path="/result/:id"
          element={
            <PageLayout>
              <Result />
            </PageLayout>
          }
        />

        {/* Catch-all redirect to Overview */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
