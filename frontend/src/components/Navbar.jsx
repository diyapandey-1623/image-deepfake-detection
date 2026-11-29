import React, { useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { Check, Search, Menu, X } from 'lucide-react'

export default function Navbar() {
  const location = useLocation()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const isCurrent = (path) => {
    if (path === '/' && (location.pathname === '/' || location.pathname === '')) return true
    if (path !== '/' && location.pathname.startsWith(path)) return true
    return false
  }

  const navLinks = [
    { label: '01 Overview', to: '/' },
    { label: '02 Detect', to: '/detect' },
    { label: '03 History', to: '/history' },
    { label: '04 About Us', to: '/about' },
  ]

  return (
    <header className="sticky top-0 z-50 bg-onyx/95 backdrop-blur-md border-b border-chalk/15 text-chalk transition-colors duration-200 ease-out">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-20">
          {/* Brand Logo */}
          <Link
            to="/"
            className="flex items-center gap-3 group focus-ring rounded-lg"
          >
            <div className="w-10 h-10 rounded-lg bg-chalk/10 border border-chalk/15 shadow-panel flex items-center justify-center transition-transform duration-200 ease-out group-hover:scale-105">
              <Check className="w-5 h-5 text-violet" strokeWidth={2.5} />
            </div>
            <div className="flex flex-col">
              <span className="font-heading font-extrabold text-2xl tracking-tight text-chalk leading-none">
                FakeLens
              </span>
              <span className="font-mono text-[10px] text-chalk/70 tracking-widest uppercase mt-1">
                Face Forensics
              </span>
            </div>
          </Link>

          {/* Desktop Navigation Links */}
          <nav aria-label="Primary navigation" className="hidden lg:flex items-center gap-8 font-mono text-xs tracking-wide">
            {navLinks.map((link) => {
              const active = isCurrent(link.to)
              return (
                <Link
                  key={link.to}
                  to={link.to}
                  className={`relative py-2 font-semibold transition-colors duration-200 ease-out hover:text-chalk focus-ring rounded-lg ${
                    active ? 'text-chalk' : 'text-chalk/75'
                  }`}
                >
                  {link.label}
                  {active && (
                    <span className="absolute bottom-0 left-0 w-full h-0.5 bg-violet rounded-lg shadow-violet-glow" />
                  )}
                </Link>
              )
            })}
          </nav>

          {/* Right Action CTA (Electric Violet Button) */}
          <div className="hidden lg:flex items-center gap-4">
            <Link
              to="/detect"
              className="inline-flex items-center gap-2 px-4 py-2 bg-violet hover:bg-violet-dark text-chalk font-mono text-xs font-semibold rounded-lg border border-violet shadow-violet-glow transition-all duration-200 ease-out focus-ring"
            >
              <Search className="w-4 h-4 stroke-[2]" />
              <span>Scan Image</span>
            </Link>
          </div>

          {/* Mobile Menu Hamburger */}
          <div className="flex lg:hidden">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 rounded-lg border border-chalk/15 bg-chalk/10 text-chalk shadow-panel transition-colors duration-200 ease-out focus-ring"
              aria-label="Toggle navigation menu"
              aria-expanded={mobileMenuOpen}
            >
              {mobileMenuOpen ? <X className="w-5 h-5 stroke-[2]" /> : <Menu className="w-5 h-5 stroke-[2]" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Menu Dropdown */}
      {mobileMenuOpen && (
        <div className="lg:hidden border-t border-chalk/15 bg-onyx px-4 pt-3 pb-6 space-y-2 font-mono text-sm">
          {navLinks.map((link) => {
            const active = isCurrent(link.to)
            return (
              <Link
                key={link.to}
                to={link.to}
                onClick={() => setMobileMenuOpen(false)}
                className={`block px-3 py-2 rounded-lg transition-colors duration-200 ease-out ${
                  active
                    ? 'bg-chalk/10 text-chalk font-bold border-l-2 border-violet'
                    : 'text-chalk/75 hover:bg-chalk/5 hover:text-chalk'
                }`}
              >
                {link.label}
              </Link>
            )
          })}
          <div className="pt-3">
            <Link
              to="/detect"
              onClick={() => setMobileMenuOpen(false)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 bg-violet hover:bg-violet-dark text-chalk font-mono text-xs font-semibold rounded-lg border border-violet shadow-violet-glow"
            >
              <Search className="w-4 h-4" />
              <span>Scan Image</span>
            </Link>
          </div>
        </div>
      )}
    </header>
  )
}
