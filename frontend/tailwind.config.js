/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      onyx: {
        DEFAULT: '#121214',
      },
      chalk: {
        DEFAULT: '#F2F1EE',
      },
      violet: {
        DEFAULT: '#7B4DFF',
        dark: '#6236E0',
      },
    },
    ringColor: {
      DEFAULT: '#7B4DFF',
      violet: '#7B4DFF',
      chalk: '#F2F1EE',
    },
    ringOffsetColor: {
      DEFAULT: '#121214',
      onyx: '#121214',
      chalk: '#F2F1EE',
    },
    extend: {
      fontFamily: {
        heading: ['"Bricolage Grotesque"', 'sans-serif'],
        serif: ['"Instrument Serif"', 'Georgia', 'serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
        sans: ['"Bricolage Grotesque"', 'sans-serif'],
      },
      borderRadius: {
        sm: '8px',
        md: '8px',
        lg: '8px',
        xl: '12px',
      },
      boxShadow: {
        panel: '0 12px 32px rgba(18, 18, 20, 0.65)',
        'violet-glow': '0 0 16px rgba(123, 77, 255, 0.28)',
        'violet-glow-lg': '0 0 24px rgba(123, 77, 255, 0.40)',
      },
      letterSpacing: {
        tightest: '-0.04em',
        tighter: '-0.025em',
        widestMono: '0.12em',
      },
    },
  },
  plugins: [],
}
