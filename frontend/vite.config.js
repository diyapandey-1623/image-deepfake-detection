import path from 'path'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      },
      '/analyze': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      },
      '/predict': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      },
      '/history': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        bypass(req) {
          if (req.headers.accept && req.headers.accept.includes('text/html')) {
            return '/index.html'
          }
        }
      },
      '/report': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true
      }
    }
  }
})
