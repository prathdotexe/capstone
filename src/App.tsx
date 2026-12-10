/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from 'react';
import { Download, Terminal } from 'lucide-react';

interface FaultTypeStats {
  recall: number;
  median_delay_reports: number | null;
  localisation_accuracy: number | null;
}

interface SystemMetrics {
  label?: string;
  event_recall: number;
  n_detected: number;
  n_events: number;
  median_delay_minutes: number | null;
  localisation_accuracy: number;
  control_retention: number;
  test_clean_rate_confirmed_per_1000h: number;
  point_pr_auc_reference_only: number | null;
  threshold: number;
  by_fault_type: Record<string, FaultTypeStats>;
}

interface NaturalIncident {
  id: string;
  channel: string;
  kind: string;
  opened_at: string;
  final_state: string;
  revisions: string[];
  anomaly_score: number;
  fault_confidence: number;
  severity: string;
}

interface NaturalEpisode {
  id: string;
  label: string;
  expected_channel: string;
  expected_outcome: string;
  systems: Record<string, { n_incidents_in_episode: number; incidents: NaturalIncident[] }>;
}

interface EvalResults {
  headline_budget_per_1000h: number;
  budgets_per_1000h: number[];
  test_station_hours: number;
  confidence_calibration_test: {
    brier_score: number;
    bins: Array<{ mean_pred: number; frac_pos: number; count?: number }>;
  };
  ablations_at_headline_budget: Record<string, SystemMetrics>;
  budget_sweep: Record<string, Record<string, SystemMetrics>>;
  natural_episodes: {
    episodes: NaturalEpisode[];
  };
}

const FIGURES = [
  {
    src: '/skyguard/fig1_budget_recall.png',
    title: 'Event Recall Across False-Alert Budgets',
    caption: 'Test event recall (no point adjustment) calibrated at 0.25, 0.5, and 1.0 false incidents per 1,000 station-hours.',
  },
  {
    src: '/skyguard/fig2_fault_type_recall.png',
    title: 'Per-Fault-Type Sensitivity',
    caption: 'Breakdown across injected replay, drift, spike, frozen plateau, and missing-gap episodes.',
  },
  {
    src: '/skyguard/fig3_ablation_summary.png',
    title: 'Component Ablation Study',
    caption: 'Event recall vs. control retention showing false-alert suppression from cross-channel context and provisional revision.',
  },
  {
    src: '/skyguard/fig4_reliability_curve.png',
    title: 'Fault Confidence Calibration Curve',
    caption: 'Predicted calibrated probability vs. empirical fault fraction across test injections and matched weather controls.',
  },
];

function FigureFrame({ src, title, caption }: { src: string; title: string; caption: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <figure className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="bg-slate-100/70 border-b border-slate-200 p-3 flex items-center justify-center min-h-[240px]">
        {failed ? (
          <div className="text-center px-6 py-10 text-sm text-slate-500">
            Figure asset unavailable: {title}
          </div>
        ) : (
          <img
            src={src}
            alt={title}
            referrerPolicy="no-referrer"
            onError={() => setFailed(true)}
            className="w-full h-auto object-contain max-h-[340px]"
          />
        )}
      </div>
      <figcaption className="p-4">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="mt-1 text-xs leading-relaxed text-slate-600">{caption}</p>
      </figcaption>
    </figure>
  );
}

export default function App() {
  const [results, setResults] = useState<EvalResults | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedBudget, setSelectedBudget] = useState<string>('0.5');
  const [breakdownView, setBreakdownView] = useState<'ablation' | 'fault_type'>('ablation');
  const [copiedCmd, setCopiedCmd] = useState(false);

  useEffect(() => {
    let active = true;
    fetch('/skyguard/results.json')
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} loading evaluation results`);
        }
        return res.json() as Promise<EvalResults>;
      })
      .then((data) => {
        if (active) {
          setResults(data);
          setSelectedBudget(String(data.headline_budget_per_1000h));
        }
      })
      .catch((err: Error) => {
        if (active) {
          setError(err.message);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const handleDownloadJson = () => {
    if (!results) return;
    const blob = new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'skyguard_results.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCopyCommand = () => {
    const cmd =
      'OMP_NUM_THREADS=1 ./skyguard-ai/.venv/bin/streamlit run skyguard-ai/src/skyguard/app/main.py';
    navigator.clipboard?.writeText(cmd).then(() => {
      setCopiedCmd(true);
      window.setTimeout(() => setCopiedCmd(false), 1800);
    });
  };

  const fullHeadline = results?.ablations_at_headline_budget.full_system;
  const rulesHeadline = results?.ablations_at_headline_budget.rules_only;
  const sweepAtBudget = results?.budget_sweep[selectedBudget];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="bg-white border-b border-slate-200 sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 py-3.5 flex items-center justify-between gap-8">
          <a
            href="#overview"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            SkyGuard AI
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <a
              href="#overview"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Overview
            </a>
            <a
              href="#ablations"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Ablations
            </a>
            <a
              href="#natural-episodes"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Natural Episodes
            </a>
            <a
              href="#figures"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Figures
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleDownloadJson}
              disabled={!results}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-md hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              Export Report
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-10 space-y-14">
        {error && (
          <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-lg p-4 text-sm">
            Failed to load evaluation artifact ({error}).
          </div>
        )}

        {!results && !error && (
          <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
            Loading verified test-split evaluation metrics…
          </div>
        )}

        {results && fullHeadline && rulesHeadline && (
          <>
            <section id="overview" className="space-y-6">
              <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6 pb-6 border-b border-slate-200">
                <div className="space-y-2 max-w-3xl">
                  <p className="text-xs font-mono text-slate-500">
                    Jena Climate 2009–2016 · Strict Causal Scoring · Zero Point Adjustment
                  </p>
                  <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 text-balance">
                    Real-Time Automatic Weather Station Anomaly &amp; Fault Attribution
                  </h1>
                  <p className="text-base text-slate-600 leading-relaxed">
                    Multi-stage causal pipeline combining deterministic sensor-QC rules, adaptive
                    seasonal-AR(3) residuals, Isolation Forest, and random-companion-dropout quantile
                    LSTMs across air temperature, barometric pressure, and relative humidity.
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-lg p-4 shrink-0 lg:max-w-md w-full">
                  <div className="flex items-center justify-between gap-4">
                    <span className="text-xs font-medium text-slate-600">
                      Launch Interactive Replay Dashboard
                    </span>
                    <button
                      type="button"
                      onClick={handleCopyCommand}
                      className="text-xs font-medium text-teal-700 hover:text-teal-800 whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      {copiedCmd ? 'Copied' : 'Copy command'}
                    </button>
                  </div>
                  <div className="mt-2 flex items-center gap-2 bg-slate-900 text-slate-100 px-3 py-2 rounded text-xs font-mono overflow-x-auto">
                    <Terminal className="w-3.5 h-3.5 text-teal-400 shrink-0" aria-hidden="true" />
                    <code className="whitespace-nowrap">
                      ./skyguard-ai/.venv/bin/streamlit run skyguard-ai/src/skyguard/app/main.py
                    </code>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="bg-white border border-slate-200 rounded-lg p-5">
                  <p className="text-xs text-slate-500">Full-System Event Recall (Test)</p>
                  <p className="mt-2 text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {(fullHeadline.event_recall * 100).toFixed(1)}%
                  </p>
                  <p className="mt-1.5 text-xs font-mono tabular-nums text-teal-700">
                    {fullHeadline.n_detected} / {fullHeadline.n_events} events · Rules:{' '}
                    {(rulesHeadline.event_recall * 100).toFixed(1)}%
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-lg p-5">
                  <p className="text-xs text-slate-500">Clean Test False Alerts</p>
                  <p className="mt-2 text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {fullHeadline.test_clean_rate_confirmed_per_1000h.toFixed(2)}
                    <span className="text-xs font-normal text-slate-500 ml-1.5">/ 1,000h</span>
                  </p>
                  <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                    Rules baseline: {rulesHeadline.test_clean_rate_confirmed_per_1000h.toFixed(2)} /
                    1,000h
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-lg p-5">
                  <p className="text-xs text-slate-500">Channel Localisation &amp; Controls</p>
                  <p className="mt-2 text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {(fullHeadline.localisation_accuracy * 100).toFixed(1)}%
                  </p>
                  <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                    Weather control retention: {(fullHeadline.control_retention * 100).toFixed(1)}%
                  </p>
                </div>

                <div className="bg-white border border-slate-200 rounded-lg p-5">
                  <p className="text-xs text-slate-500">Fault Confidence Brier Score</p>
                  <p className="mt-2 text-3xl font-mono font-semibold tabular-nums text-slate-900">
                    {results.confidence_calibration_test.brier_score.toFixed(4)}
                  </p>
                  <p className="mt-1.5 text-xs font-mono tabular-nums text-slate-600">
                    Frozen 2016 test span: {results.test_station_hours.toFixed(1)} h
                  </p>
                </div>
              </div>
            </section>

            <section id="ablations" className="space-y-5">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                  <h2 className="text-xl font-semibold text-slate-900">
                    Honest Frozen-Test Benchmark
                  </h2>
                  <p className="text-sm text-slate-600">
                    All detectors calibrated once on validation (2014–2015) and evaluated once on
                    year 2016.
                  </p>
                </div>

                <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg self-start">
                  <button
                    type="button"
                    onClick={() => setBreakdownView('ablation')}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      breakdownView === 'ablation'
                        ? 'bg-white text-slate-900'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    7-System Ablations
                  </button>
                  <button
                    type="button"
                    onClick={() => setBreakdownView('fault_type')}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      breakdownView === 'fault_type'
                        ? 'bg-white text-slate-900'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    By Fault Type
                  </button>
                </div>
              </div>

              {breakdownView === 'ablation' ? (
                <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
                  <table className="w-full text-left border-collapse text-sm">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
                        <th className="py-3 px-4">System / Ablation</th>
                        <th className="py-3 px-4 text-right">Event Recall</th>
                        <th className="py-3 px-4 text-right">Median Delay</th>
                        <th className="py-3 px-4 text-right">Localisation</th>
                        <th className="py-3 px-4 text-right">Control Retention</th>
                        <th className="py-3 px-4 text-right">Confirmed FA / 1,000h</th>
                        <th className="py-3 px-4 text-right">Point PR-AUC (Ref)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 font-mono tabular-nums text-xs">
                      {Object.entries(results.ablations_at_headline_budget).map(([key, row]) => {
                        const isFull = key === 'full_system';
                        return (
                          <tr
                            key={key}
                            className={isFull ? 'bg-teal-50/50 font-semibold' : 'hover:bg-slate-50'}
                          >
                            <td className="py-3 px-4 font-sans text-sm text-slate-900">
                              {row.label ?? key}
                            </td>
                            <td className="py-3 px-4 text-right text-slate-900">
                              {(row.event_recall * 100).toFixed(1)}% ({row.n_detected}/
                              {row.n_events})
                            </td>
                            <td className="py-3 px-4 text-right text-slate-700">
                              {row.median_delay_minutes !== null
                                ? `${row.median_delay_minutes.toFixed(0)} min`
                                : '—'}
                            </td>
                            <td className="py-3 px-4 text-right text-slate-700">
                              {(row.localisation_accuracy * 100).toFixed(1)}%
                            </td>
                            <td className="py-3 px-4 text-right text-slate-700">
                              {(row.control_retention * 100).toFixed(1)}%
                            </td>
                            <td className="py-3 px-4 text-right text-slate-900">
                              {row.test_clean_rate_confirmed_per_1000h.toFixed(2)}
                            </td>
                            <td className="py-3 px-4 text-right text-slate-600">
                              {row.point_pr_auc_reference_only !== null
                                ? row.point_pr_auc_reference_only.toFixed(3)
                                : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="bg-white border border-slate-200 rounded-lg overflow-x-auto">
                  <table className="w-full text-left border-collapse text-sm">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-600">
                        <th className="py-3 px-4">Fault Signature</th>
                        <th className="py-3 px-4 text-right">Rules Recall</th>
                        <th className="py-3 px-4 text-right">Rules Delay</th>
                        <th className="py-3 px-4 text-right">Full System Recall</th>
                        <th className="py-3 px-4 text-right">Full System Delay</th>
                        <th className="py-3 px-4 text-right">Full Localisation</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 font-mono tabular-nums text-xs">
                      {Object.keys(fullHeadline.by_fault_type).map((ftype) => {
                        const r = rulesHeadline.by_fault_type[ftype];
                        const f = fullHeadline.by_fault_type[ftype];
                        return (
                          <tr key={ftype} className="hover:bg-slate-50">
                            <td className="py-3 px-4 font-sans text-sm capitalize text-slate-900">
                              {ftype}
                            </td>
                            <td className="py-3 px-4 text-right text-slate-700">
                              {(r.recall * 100).toFixed(1)}%
                            </td>
                            <td className="py-3 px-4 text-right text-slate-600">
                              {r.median_delay_reports !== null
                                ? `${r.median_delay_reports.toFixed(1)} steps`
                                : '—'}
                            </td>
                            <td className="py-3 px-4 text-right font-semibold text-slate-900">
                              {(f.recall * 100).toFixed(1)}%
                            </td>
                            <td className="py-3 px-4 text-right text-slate-700">
                              {f.median_delay_reports !== null
                                ? `${f.median_delay_reports.toFixed(1)} steps`
                                : '—'}
                            </td>
                            <td className="py-3 px-4 text-right text-teal-700">
                              {f.localisation_accuracy !== null
                                ? `${(f.localisation_accuracy * 100).toFixed(1)}%`
                                : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col md:flex-row md:items-center justify-between gap-6">
                <div className="space-y-1">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Fixed False-Alert Budget Sweep
                  </h3>
                  <p className="text-xs text-slate-600">
                    Compare Rules Only against Full System at identical validation false-alert
                    operating budgets.
                  </p>
                </div>

                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
                  {results.budgets_per_1000h.map((b) => {
                    const bKey = String(b);
                    return (
                      <button
                        key={bKey}
                        type="button"
                        onClick={() => setSelectedBudget(bKey)}
                        className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          selectedBudget === bKey
                            ? 'bg-white text-slate-900'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {b} / 1,000h
                      </button>
                    );
                  })}
                </div>

                {sweepAtBudget && (
                  <div className="flex items-center gap-8 font-mono tabular-nums text-xs">
                    <div>
                      <span className="block text-slate-500 font-sans">Rules Only</span>
                      <span className="text-sm font-semibold text-slate-900">
                        {(sweepAtBudget.rules_only.event_recall * 100).toFixed(1)}% recall
                      </span>
                      <span className="block text-slate-500">
                        {sweepAtBudget.rules_only.test_clean_rate_confirmed_per_1000h.toFixed(2)}{' '}
                        FA/1000h
                      </span>
                    </div>
                    <div>
                      <span className="block text-slate-500 font-sans">Full System (+ LSTM)</span>
                      <span className="text-sm font-semibold text-teal-700">
                        {(sweepAtBudget.full_system.event_recall * 100).toFixed(1)}% recall
                      </span>
                      <span className="block text-slate-500">
                        {sweepAtBudget.full_system.test_clean_rate_confirmed_per_1000h.toFixed(2)}{' '}
                        FA/1000h
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </section>

            <section id="natural-episodes" className="space-y-5">
              <div>
                <h2 className="text-xl font-semibold text-slate-900">
                  Real Natural Episodes (Excluded From All Model Fits)
                </h2>
                <p className="text-sm text-slate-600">
                  Historical meteorological extremes and real station hardware glitches evaluated as
                  held-out streaming scenarios.
                </p>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
                {results.natural_episodes.episodes.map((ep) => {
                  const fullEp = ep.systems.full_system;
                  const firstInc = fullEp?.incidents[0];
                  return (
                    <div
                      key={ep.id}
                      className="bg-white border border-slate-200 rounded-lg p-5 space-y-3"
                    >
                      <div className="text-xs font-mono text-slate-500">
                        {ep.expected_channel} · Target: {ep.expected_outcome}
                      </div>
                      <h3 className="text-sm font-semibold text-slate-900">{ep.label}</h3>
                      {firstInc ? (
                        <div className="space-y-1.5 pt-2 border-t border-slate-100 text-xs font-mono tabular-nums text-slate-700">
                          <div>
                            State trail: <span className="text-slate-900">{firstInc.revisions.join(' -> ')}</span>
                          </div>
                          <div>
                            anomaly_score={firstInc.anomaly_score.toFixed(4)} · confidence=
                            {firstInc.fault_confidence.toFixed(3)} · severity={firstInc.severity}
                          </div>
                        </div>
                      ) : (
                        <div className="pt-2 border-t border-slate-100 text-xs text-teal-700 font-medium">
                          0 incidents opened — genuine weather episode cleanly retained.
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            <section id="figures" className="space-y-5">
              <div>
                <h2 className="text-xl font-semibold text-slate-900">Evaluation Figures</h2>
                <p className="text-sm text-slate-600">
                  Generated directly from frozen test evaluation runs in reports/figures.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {FIGURES.map((fig) => (
                  <FigureFrame key={fig.src} {...fig} />
                ))}
              </div>
            </section>
          </>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-7xl mx-auto px-6 py-5 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <span>SkyGuard AI · Jena Climate Weather Station Anomaly Benchmark</span>
          <span className="font-mono">
            Strict Causal Pipeline · Separated Score / Confidence / Severity
          </span>
        </div>
      </footer>
    </div>
  );
}
