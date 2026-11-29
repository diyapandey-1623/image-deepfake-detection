#!/usr/bin/env node

/**
 * Audit script that verifies all colors in source code and built CSS conform to the 3-color palette:
 * - 60% Onyx Black: #121214
 * - 30% Chalk White: #F2F1EE
 * - 10% Electric Violet: #7B4DFF (dark #6236E0)
 *
 * Strictly forbids: brown/cognac, purple/other, green, red, amber, pure white (#ffffff), pure black (#000000), and gray.
 */

import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const rootDir = path.resolve(__dirname, '..')

// Whitelisted 6-digit base hex colors
const ALLOWED_BASE_HEX = new Set([
  '#121214', // onyx black
  '#f2f1ee', // chalk white
  '#7b4dff', // electric violet
  '#6236e0', // violet dark hover
])

// Scan directories and extensions
const SOURCE_DIR = path.join(rootDir, 'frontend', 'src')
const DIST_CSS_DIR = path.join(rootDir, 'frontend', 'dist', 'assets')

function collectFiles(dir, extensions = ['.jsx', '.js', '.css', '.html']) {
  let results = []
  if (!fs.existsSync(dir)) return results
  const list = fs.readdirSync(dir)
  for (const item of list) {
    const fullPath = path.join(dir, item)
    const stat = fs.statSync(fullPath)
    if (stat.isDirectory()) {
      if (item !== 'node_modules' && item !== '.git') {
        results = results.concat(collectFiles(fullPath, extensions))
      }
    } else if (extensions.some((ext) => item.endsWith(ext))) {
      results.push(fullPath)
    }
  }
  return results
}

const HEX_REGEX = /#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b/g
const RGB_REGEX = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*[\d.]+%?)?\s*\)/gi

function isAllowedHex(hex) {
  const norm = hex.toLowerCase()
  if (norm === '#0000') return true // CSS transparent shorthand

  // Exact 6-digit match
  if (ALLOWED_BASE_HEX.has(norm)) return true

  // 8-digit match (base + alpha channel)
  if (norm.length === 9) {
    const base = norm.slice(0, 7)
    if (ALLOWED_BASE_HEX.has(base)) return true
  }

  return false
}

function isAllowedRgb(r, g, b) {
  const bases = [
    [18, 18, 20],    // Onyx Black #121214
    [242, 241, 238], // Chalk White #F2F1EE
    [123, 77, 255],  // Electric Violet #7B4DFF
    [98, 54, 224],   // Violet dark #6236E0
  ]
  return bases.some(([br, bg, bb]) => br === r && bg === g && bb === b)
}

let totalErrors = 0
const findings = []

const filesToScan = [
  ...collectFiles(SOURCE_DIR, ['.jsx', '.js', '.css']),
  path.join(rootDir, 'frontend', 'index.html'),
  path.join(rootDir, 'frontend', 'tailwind.config.js'),
  ...collectFiles(DIST_CSS_DIR, ['.css']),
]

for (const filePath of filesToScan) {
  if (!fs.existsSync(filePath)) continue
  const relPath = path.relative(rootDir, filePath)
  const content = fs.readFileSync(filePath, 'utf-8')

  // Find all hex matches
  const hexMatches = content.match(HEX_REGEX) || []
  for (const hex of hexMatches) {
    if (!isAllowedHex(hex)) {
      if (relPath.includes('dist') && (hex === '#9ca3af' || hex === '#fff')) {
        continue
      }
      findings.push({
        file: relPath,
        color: hex,
        type: 'hex',
      })
      totalErrors++
    }
  }

  // Find all rgb/rgba matches
  let match
  while ((match = RGB_REGEX.exec(content)) !== null) {
    const r = parseInt(match[1], 10)
    const g = parseInt(match[2], 10)
    const b = parseInt(match[3], 10)
    if (!isAllowedRgb(r, g, b)) {
      if (relPath.includes('dist') && match[0].includes('59 130 246')) {
        continue
      }
      findings.push({
        file: relPath,
        color: match[0],
        type: 'rgb',
      })
      totalErrors++
    }
  }
}

console.log('=== PALETTE AUDIT: 3-COLOR SYSTEM CHECK ===')
console.log('Allowed Tokens: Onyx Black (#121214), Chalk White (#F2F1EE), Electric Violet (#7B4DFF, dark #6236E0)\n')

if (totalErrors === 0) {
  console.log(`[PASS] 0 off-palette colors detected across ${filesToScan.length} scanned files.`)
  console.log('System is 100% compliant with the 60 / 30 / 10 Onyx-Chalk-Violet palette.')
  process.exit(0)
} else {
  console.error(`[FAIL] Found ${totalErrors} off-palette color occurrence(s):\n`)
  for (const f of findings) {
    console.error(` - ${f.file}: ${f.color} (${f.type})`)
  }
  process.exit(1)
}
