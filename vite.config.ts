import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import {defineConfig, type Plugin} from 'vite';

const SKYGUARD_REPORT_FILES = new Set([
  'results.json',
  'fig1_budget_recall.png',
  'fig2_fault_type_recall.png',
  'fig3_ablation_summary.png',
  'fig4_reliability_curve.png',
]);

function skyguardReportArtifacts(): Plugin {
  const reportRoot = path.resolve(__dirname, 'skyguard-ai/reports');
  const figureRoot = path.join(reportRoot, 'figures');

  return {
    name: 'skyguard-report-artifacts',
    configureServer(server) {
      server.middlewares.use('/skyguard', (req, res, next) => {
        let requestedPath;
        try {
          requestedPath = decodeURIComponent((req.url ?? '/').split('?')[0]).replace(/^\/+/, '');
        } catch {
          next();
          return;
        }

        if (!SKYGUARD_REPORT_FILES.has(requestedPath)) {
          next();
          return;
        }

        const sourcePath = requestedPath === 'results.json'
          ? path.join(reportRoot, requestedPath)
          : path.join(figureRoot, requestedPath);

        if (!fs.existsSync(sourcePath)) {
          next();
          return;
        }

        res.setHeader(
          'Content-Type',
          requestedPath.endsWith('.json') ? 'application/json; charset=utf-8' : 'image/png',
        );
        res.setHeader('Cache-Control', 'no-cache');
        fs.createReadStream(sourcePath).pipe(res);
      });
    },
    closeBundle(error) {
      if (error) return;

      const outputDir = path.resolve(__dirname, 'dist/skyguard');
      fs.mkdirSync(outputDir, {recursive: true});

      for (const filename of SKYGUARD_REPORT_FILES) {
        const sourcePath = filename === 'results.json'
          ? path.join(reportRoot, filename)
          : path.join(figureRoot, filename);

        if (!fs.existsSync(sourcePath)) {
          throw new Error(`Missing SkyGuard report artifact: ${sourcePath}`);
        }

        fs.copyFileSync(sourcePath, path.join(outputDir, filename));
      }
    },
  };
}

export default defineConfig(() => {
  return {
    plugins: [
      react(),
      tailwindcss(),
      // Copies src/assets into dist/ so root-relative URLs like
      // "/src/assets/images/..." (e.g. generate_image output) still resolve
      // in production builds. Do not remove.
      {
        name: 'copy-unbundled-src-assets',
        apply: 'build',
        closeBundle(error?: Error): void {
          if (error) {
            return;
          }
          const distDir = path.resolve(__dirname, 'dist');
          const srcAssets = path.resolve(__dirname, 'src/assets');
          const distAssets = path.resolve(distDir, 'src/assets');
          if (fs.existsSync(distDir) && fs.existsSync(srcAssets)) {
            fs.cpSync(srcAssets, distAssets, {recursive: true, force: true});
          }
        },
      },
      skyguardReportArtifacts(),
    ],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, '.'),
      },
    },
    server: {
      // HMR is disabled in AI Studio via DISABLE_HMR env var.
      // Do not modify—file watching is disabled to prevent flickering during agent edits.
      hmr: process.env.DISABLE_HMR !== 'true',
      // Disable file watching when DISABLE_HMR is true to save CPU during agent edits.
      watch: process.env.DISABLE_HMR === 'true' ? null : {},
    },
  };
});
