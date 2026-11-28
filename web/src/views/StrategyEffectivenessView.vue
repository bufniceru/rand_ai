<script setup lang="ts">
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table";
import { Button as UiButton } from "@/components/ui/button";
import { Input as UiInput } from "@/components/ui/input";
import { NativeSelect as UiSelect } from "@/components/ui/native-select";
import { computed, ref, watch } from "vue";
import { strategyNames } from "../lib/strategyNames";
import { strategyColor } from "../lib/strategyColors";
import { strategyHitCurve, strategyPerformance } from "../lib/strategyPerformance";
import { primaryStudyStrategies, strategyStudyScope } from "../lib/strategyStudy";
import StrategyPerformanceLegend from "../components/StrategyPerformanceLegend.vue";
import type {
  AnalysisPayload,
  StrategyEfficacyRecord,
  StrategyId,
} from "../types";

const props = defineProps<{ analysis: AnalysisPayload }>();

type HistoryScope = "all" | 100 | 250 | 500;
type EffectivenessMode = "cumulative" | "rolling";

const randomExpectedHits = 36 / 49;
const exactHitLevels = [6, 5, 4, 3, 2, 1, 0] as const;
const chartWidth = 1100;
const chartHeight = 500;
const chartLeft = 64;
const chartRight = 24;
const chartTop = 28;
const chartBottom = 58;
const historyScope = ref<HistoryScope>("all");
const effectivenessMode = ref<EffectivenessMode>("cumulative");
const rollingWindow = ref(25);
const visibleStrategyIds = ref<Set<StrategyId>>(new Set());



const records = computed(() => props.analysis.strategyEfficacyHistory);
const scopedRecords = computed(() => {
  if (historyScope.value === "all") return records.value;
  return records.value.slice(-historyScope.value);
});
const strategyIds = computed(() => {
  const ids = new Set<StrategyId>();
  for (const record of records.value) {
    for (const strategyId of Object.keys(record.strategyHits) as StrategyId[]) {
      ids.add(strategyId);
    }
  }
  return [...ids];
});
const strategyRows = computed(() =>
  strategyIds.value
    .map((id) => {
      const { hits, average, drawCount, distribution } = strategyPerformance(scopedRecords.value, id);
      const exactHitDraws = exactHitLevels.map((hitCount) => ({
        hitCount,
        draws: distribution[hitCount],
      }));
      return {
        id,
        name: strategyNames[id] ?? id,
        color: strategyColor(id),
        hits,
        average,
        drawCount,
        lift: average - randomExpectedHits,
        exactHitDraws,
      };
    })
    .filter(row => row.drawCount > 0)
    .sort(
      (left, right) =>
        right.average - left.average || left.name.localeCompare(right.name),
    ),
);
const primaryRows = computed(() => primaryStudyStrategies(strategyRows.value));
const alternativeRows = computed(() => strategyRows.value.filter(row => !primaryRows.value.includes(row)));

watch(
  strategyRows,
  (rows) => {
    if (visibleStrategyIds.value.size > 0 || rows.length === 0) return;
    visibleStrategyIds.value = new Set(primaryStudyStrategies(rows).slice(0, 6).map((row) => row.id));
  },
  { immediate: true },
);

const lineSeries = computed(() =>
  strategyRows.value
    .filter((row) => visibleStrategyIds.value.has(row.id))
    .map((row) => ({
      ...row,
      values: effectivenessValues(scopedRecords.value, row.id),
    })),
);
const chartMaximum = computed(() => {
  const values = lineSeries.value.flatMap((series) => series.values).filter((value): value is number => value !== null);
  const maximum = Math.max(randomExpectedHits, ...values, 1);
  return Math.ceil(maximum * 4) / 4;
});
const yTicks = computed(() =>
  Array.from({ length: 6 }, (_value, index) => {
    const value = (chartMaximum.value * index) / 5;
    return { value, y: yForValue(value) };
  }),
);
const xTicks = computed(() => {
  const count = scopedRecords.value.length;
  if (count === 0) return [];
  const tickCount = Math.min(8, count);
  const indexes = new Set<number>();
  for (let tick = 0; tick < tickCount; tick += 1) {
    indexes.add(Math.round((tick * (count - 1)) / Math.max(tickCount - 1, 1)));
  }
  return [...indexes].map((index) => ({
    index,
    draw: scopedRecords.value[index].targetDrawNumber,
  }));
});
const bestStrategy = computed(() => strategyRows.value[0] ?? null);

function effectivenessValues(
  source: StrategyEfficacyRecord[],
  strategyId: StrategyId,
): (number | null)[] {
  return strategyHitCurve(source, strategyId, effectivenessMode.value === "rolling" ? rollingWindow.value : undefined);
}

function xForIndex(index: number): number {
  const count = Math.max(scopedRecords.value.length - 1, 1);
  return chartLeft + (index / count) * (chartWidth - chartLeft - chartRight);
}

function yForValue(value: number): number {
  const plotHeight = chartHeight - chartTop - chartBottom;
  return chartTop + plotHeight - (value / chartMaximum.value) * plotHeight;
}

function seriesPath(values: (number | null)[]): string {
  let connected = false;
  return values
    .map((value, index) => {
      if (value === null) { connected = false; return ""; }
      const command = connected ? "L" : "M";
      connected = true;
      return `${command} ${xForIndex(index).toFixed(2)} ${yForValue(value).toFixed(2)}`;
    })
    .join(" ");
}

function setStrategyVisible(strategyId: StrategyId, visible: boolean): void {
  const next = new Set(visibleStrategyIds.value);
  if (visible) next.add(strategyId);
  else next.delete(strategyId);
  visibleStrategyIds.value = next;
}

function showTopStrategies(): void {
  visibleStrategyIds.value = new Set(
    primaryRows.value.slice(0, 6).map((row) => row.id),
  );
}

function showAllStrategies(): void {
  visibleStrategyIds.value = new Set(strategyIds.value);
}

function clearStrategies(): void {
  visibleStrategyIds.value = new Set();
}

function signed(value: number): string {
  return `${value >= 0 ? "+" : ""}${value.toFixed(3)}`;
}
</script>

<template>
  <section class="workspace-view strategy-effectiveness-view">
    <header class="view-heading prediction-analysis-heading">
      <div>
        <p class="eyebrow">Walk-forward performance</p>
        <h1>Strategy effectiveness timeline</h1>
        <p>
          Follow each strategy’s average correct Top‑6 hits per draw through
          time, using only predictions made before the target draw.
        </p>
        <p>Historical strategy selection makes these comparisons exploratory. Unavailable forecasts are excluded from each strategy’s denominator.</p>
      </div>
      <div class="prediction-analysis-controls">
        <label>
          <span>Metric</span>
          <UiSelect v-model="effectivenessMode">
            <option value="cumulative">Cumulative average</option>
            <option value="rolling">Rolling average</option>
          </UiSelect>
        </label>
        <label v-if="effectivenessMode === 'rolling'">
          <span>Rolling draws</span>
          <UiInput v-model.number="rollingWindow" min="2" max="250" type="number" />
        </label>
        <label>
          <span>History</span>
          <UiSelect v-model="historyScope">
            <option value="all">All evaluated draws</option>
            <option :value="100">Latest 100</option>
            <option :value="250">Latest 250</option>
            <option :value="500">Latest 500</option>
          </UiSelect>
        </label>
      </div>
    </header>

    <div class="prediction-analysis-facts">
      <article>
        <span>Evaluated draws</span>
        <strong>{{ scopedRecords.length.toLocaleString() }}</strong>
      </article>
      <article>
        <span>Strategies measured</span>
        <strong>{{ strategyRows.length }}</strong>
      </article>
      <article>
        <span>Leading strategy</span>
        <strong>{{ bestStrategy?.name ?? "—" }}</strong>
        <small>{{ bestStrategy?.average.toFixed(3) ?? "0.000" }} hits/draw</small>
      </article>
      <article>
        <span>Random expectation</span>
        <strong>{{ randomExpectedHits.toFixed(3) }} hits/draw</strong>
        <small>Six selections from 49 numbers</small>
      </article>
    </div>

    <section class="strategy-ranking-panel hit-distribution-panel">
      <header>
        <div>
          <h2>Draws by exact match count</h2>
          <p>
            Number of evaluated draws where each strategy’s prior Top‑6
            prediction matched exactly 0–6 winning numbers. Each strategy uses its own available forecasts.
          </p>
        </div>
      </header>
      <div class="prediction-summary-table-wrap">
        <Table class="hit-distribution-table">
          <TableHeader>
            <TableRow>
              <TableHead>Strategy</TableHead>
              <TableHead v-for="hitCount in exactHitLevels" :key="hitCount">
                Exactly {{ hitCount }}
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow v-for="row in strategyRows" :key="row.id">
              <TableHead scope="row">
                <i
                  class="strategy-rank-color"
                  :style="{ '--strategy-line-color': row.color }"
                />
                {{ row.name }}
              </TableHead>
              <TableCell
                v-for="bucket in row.exactHitDraws"
                :key="bucket.hitCount"
                :class="{ 'has-exact-hits': bucket.draws > 0 }"
                :title="`${row.name}: ${bucket.draws} draws with exactly ${bucket.hitCount} hits`"
              >
                {{ bucket.draws.toLocaleString() }}
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </div>
    </section>

    <section class="strategy-timeline-panel">
      <header>
        <div>
          <h2>
            {{
              effectivenessMode === "cumulative"
                ? "Cumulative average hits per draw"
                : `${rollingWindow}-draw rolling average hits`
            }}
          </h2>
          <p>Dashed reference line: uniform random Top‑6 expectation.</p>
        </div>
        <div class="strategy-visibility-actions">
          <UiButton variant="domain" type="button" @click="showTopStrategies">Top 6</UiButton>
          <UiButton variant="domain" type="button" @click="showAllStrategies">Show all</UiButton>
          <UiButton variant="domain" type="button" @click="clearStrategies">Clear</UiButton>
        </div>
      </header>

      <div class="strategy-timeline-layout">
        <div class="strategy-timeline-chart">
          <svg
            v-if="scopedRecords.length > 0"
            :viewBox="`0 0 ${chartWidth} ${chartHeight}`"
            role="img"
            aria-label="Strategy effectiveness line chart over draw history"
          >
            <g v-for="tick in yTicks" :key="tick.value">
              <line
                :x1="chartLeft"
                :x2="chartWidth - chartRight"
                :y1="tick.y"
                :y2="tick.y"
                class="effectiveness-grid-line"
              />
              <text
                :x="chartLeft - 12"
                :y="tick.y + 4"
                class="effectiveness-y-label"
              >{{ tick.value.toFixed(2) }}</text>
            </g>
            <g v-for="tick in xTicks" :key="tick.draw">
              <line
                :x1="xForIndex(tick.index)"
                :x2="xForIndex(tick.index)"
                :y1="chartTop"
                :y2="chartHeight - chartBottom"
                class="effectiveness-x-line"
              />
              <text
                :x="xForIndex(tick.index)"
                :y="chartHeight - 26"
                class="effectiveness-x-label"
              >{{ tick.draw }}</text>
            </g>
            <line
              :x1="chartLeft"
              :x2="chartWidth - chartRight"
              :y1="yForValue(randomExpectedHits)"
              :y2="yForValue(randomExpectedHits)"
              class="random-expectation-line"
            />
            <text
              :x="chartWidth - chartRight - 4"
              :y="yForValue(randomExpectedHits) - 7"
              class="random-expectation-label"
            >Random {{ randomExpectedHits.toFixed(3) }}</text>
            <path
              v-for="series in lineSeries"
              :key="series.id"
              :d="seriesPath(series.values)"
              :stroke="series.color"
              class="effectiveness-series"
            >
              <title>
                {{ series.name }} · {{ series.average.toFixed(3) }} hits/draw
              </title>
            </path>
            <text
              :x="chartWidth / 2"
              :y="chartHeight - 5"
              class="effectiveness-axis-title"
            >Target draw number →</text>
          </svg>
          <p v-else class="prediction-analysis-empty">
            No completed walk-forward predictions are available.
          </p>
        </div>

        <StrategyPerformanceLegend :rows="primaryRows" :selected="visibleStrategyIds" @toggle="setStrategyVisible" />
        <details v-if="alternativeRows.length" class="table-card">
          <summary>Similar methods from the study · {{ alternativeRows.length }} individual controls</summary>
          <p>{{ strategyStudyScope }}. All methods remain in the ranking and can be plotted individually.</p>
          <StrategyPerformanceLegend :rows="alternativeRows" :selected="visibleStrategyIds" @toggle="setStrategyVisible" />
        </details>
      </div>
    </section>

    <section class="strategy-ranking-panel">
      <header>
        <div>
          <h2>Effectiveness ranking for selected history</h2>
          <p>Total correct numbers and average lift over random expectation.</p>
        </div>
      </header>
      <div class="prediction-summary-table-wrap">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Rank</TableHead>
              <TableHead>Strategy</TableHead>
              <TableHead>Evaluated draws</TableHead>
              <TableHead>Correct numbers</TableHead>
              <TableHead>Hits/draw</TableHead>
              <TableHead>Lift vs random</TableHead>
              <TableHead>Relative performance</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow v-for="(row, index) in strategyRows" :key="row.id">
              <TableCell>#{{ index + 1 }}</TableCell>
              <TableHead scope="row">
                <i
                  class="strategy-rank-color"
                  :style="{ '--strategy-line-color': row.color }"
                />
                {{ row.name }}
              </TableHead>
              <TableCell>{{ row.drawCount }}</TableCell>
              <TableCell>{{ row.hits }}</TableCell>
              <TableCell>{{ row.average.toFixed(3) }}</TableCell>
              <TableCell :class="row.lift >= 0 ? 'positive-lift' : 'negative-lift'">
                {{ signed(row.lift) }}
              </TableCell>
              <TableCell>
                <div class="effectiveness-meter">
                  <i
                    :style="{
                      width: `${Math.min(100, (row.average / Math.max(bestStrategy?.average ?? 1, 0.001)) * 100)}%`,
                      background: row.color,
                    }"
                  />
                </div>
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </div>
    </section>
  </section>
</template>
