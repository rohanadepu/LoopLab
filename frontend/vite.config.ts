import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { researchEvidence } from './researchEvidence.ts'

export default defineConfig({
  base: './',
  plugins: [react(), tailwindcss(), researchEvidence()],
  server: { fs: { allow: ['..'] } },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'react-runtime', test: /node_modules[\\/]react(?:-dom|-is)?[\\/]/, priority: 20 },
            { name: 'charts', test: /node_modules[\\/](?:recharts|victory-vendor|d3-[^/\\]+)[\\/]/, priority: 10 },
          ],
        },
      },
    },
  },
})
