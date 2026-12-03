import type { RipplePredictionResponse } from "../types";

export interface RerouteOption {
  alternate_id: string;
  alternate_name: string;
  alternate_country?: string | null;
  shared_downstream_targets: string[];
  coverage_ratio: number;
  extra_transit_days: number;
  estimated_delay_saved_days: number;
}

export interface RerouteRecommendation {
  disrupted_id: string;
  disrupted_name: string;
  stage: number;
  baseline_delay_days: number;
  best_alternates: RerouteOption[];
}

interface Props {
  prediction: RipplePredictionResponse | null;
  horizonDays: number;
  reroutes: RerouteRecommendation[];
  onExportCsv: () => void;
}

const STAGES = [
  { stage: 0, label: "Tier-2" },
  { stage: 1, label: "Tier-1" },
  { stage: 2, label: "Mfr" },
  { stage: 3, label: "Ports" },
  { stage: 4, label: "Hubs" },
];

export default function RippleAnalytics({
  prediction,
  horizonDays,
  reroutes,
  onExportCsv,
}: Props) {
  if (!prediction) return null;

  const active = prediction.nodes.filter(
    (n) => n.affected && (n.arrival_day === null || n.arrival_day <= horizonDays)
  );

  const stageStats = STAGES.map(({ stage, label }) => {
    const items = active.filter((n) => n.stage === stage);
    const avgDelay = items.length
      ? items.reduce((s, x) => s + x.predicted_delay, 0) / items.length
      : 0;
    return { label, count: items.length, avgDelay: Number(avgDelay.toFixed(1)) };
  });

  return (
    <div className="analytics-strip">
      <div className="analytics-header">
        <strong>Stage Impact Breakdown (≤ {horizonDays}d)</strong>
        <button type="button" className="export-btn" onClick={onExportCsv}>
          Export CSV Report
        </button>
      </div>

      <div className="stage-bars">
        {stageStats.map((st) => (
          <div key={st.label} className="stage-bar-item">
            <span className="stage-bar-lbl">{st.label}</span>
            <span className="stage-bar-cnt">{st.count}</span>
            <span className="stage-bar-delay">
              {st.avgDelay > 0 ? `${st.avgDelay}d avg` : "—"}
            </span>
          </div>
        ))}
      </div>

      {reroutes.length > 0 && (
        <div className="reroute-box">
          <span className="section-label">PROACTIVE REROUTING OPTIONS</span>
          {reroutes.slice(0, 2).map((rec) => {
            const top = rec.best_alternates[0];
            if (!top) return null;
            return (
              <div key={rec.disrupted_id} className="reroute-row">
                <span>
                  <strong>{rec.disrupted_name}</strong> → <strong>{top.alternate_name}</strong>
                </span>
                <span className="saved-pill">
                  Saves ~{top.estimated_delay_saved_days}d
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
