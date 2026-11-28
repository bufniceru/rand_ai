<script setup lang="ts">
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table";
import { computed } from "vue";
import { buildAutocorrelationModel } from "../lib/autocorrelation";
import { themeColor, themeRevision } from "../lib/colorTemplates";
import type {
  AnalysisPayload,
  AutocorrelationLagSummary,
} from "../types";

const props = defineProps<{
  analysis: AnalysisPayload;
}>();

const model = computed(() => {
  themeRevision.value;
  return buildAutocorrelationModel(props.analysis.analysisHistory);
});
const chartScale = computed(() =>
  Math.max(
    ...model.value.lagSummaries.map((summary) => Math.abs(summary.score)),
    0.1,
  ),
);
const topPositiveOverlap = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        right.overlapDelta - left.overlapDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);
const topNegativeOverlap = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        left.overlapDelta - right.overlapDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);
const topPositiveDoublets = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        right.doubletDelta - left.doubletDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);
const topNegativeDoublets = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        left.doubletDelta - right.doubletDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);
const topPositiveTriplets = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        right.tripletDelta - left.tripletDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);
const topNegativeTriplets = computed(() =>
  [...model.value.lagSummaries]
    .sort(
      (left, right) =>
        left.tripletDelta - right.tripletDelta || left.lag - right.lag,
    )
    .slice(0, 8),
);

function decimal(value: number, digits = 3): string {
  return value.toFixed(digits);
}

function signed(value: number, digits = 3): string {
  return `${value >= 0 ? "+" : ""}${decimal(value, digits)}`;
}

function bandColor(bandId: string): string {
  return (
    model.value.bands.find((band) => band.id === bandId)?.color ?? themeColor("text.muted")
  );
}

function strongestSignal(summary: AutocorrelationLagSummary): string {
  const signals = [
    { label: "number", value: summary.numberPresenceCorrelation },
    { label: "sum", value: summary.sumCorrelation },
    { label: "odd", value: summary.oddCountCorrelation },
    { label: "low", value: summary.lowCountCorrelation },
  ].sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
  const strongest = signals[0]!;
  return `${strongest.label} ${signed(strongest.value)}`;
}
</script>

<template>
  <section class="workspace-view autocorrelation-view">
    <header class="view-header">
      <div>
        <p class="eyebrow">Serial diagnostics</p>
        <h2>Autocorrelation report</h2>
      </div>
      <p>
        Full PyLotto lag analysis across every draw in the active dataset.
      </p>
    </header>

    <aside class="warning-banner">
      Autocorrelation describes repeated historical structure. It does not make
      a future lottery result predictable.
    </aside>

    <div class="autocorrelation-facts">
      <article>
        <span>Draws analyzed</span>
        <strong>{{ model.drawCount.toLocaleString() }}</strong>
      </article>
      <article>
        <span>Maximum lag</span>
        <strong>{{ model.maxLag }}</strong>
      </article>
      <article>
        <span>Strongest lag</span>
        <strong>{{ model.strongestLag?.lag ?? "n/a" }}</strong>
      </article>
      <article>
        <span>Expected overlap</span>
        <strong>{{ decimal(model.expectedOverlap, 3) }}</strong>
      </article>
      <article>
        <span>Expected pairs</span>
        <strong>{{ decimal(model.expectedDoublets, 3) }}</strong>
      </article>
      <article>
        <span>Expected triplets</span>
        <strong>{{ decimal(model.expectedTriplets, 3) }}</strong>
      </article>
    </div>

    <article class="autocorrelation-panel autocorrelation-interpretation">
      <h3>Interpretation</h3>
      <p>{{ model.interpretation }}</p>
      <div class="autocorrelation-bands">
        <div
          v-for="band in model.bands"
          :key="band.id"
          :style="{ '--autocorrelation-color': band.color }"
        >
          <i aria-hidden="true" />
          <span>
            <strong>{{ band.label }}</strong>
            <small>{{ band.description }}</small>
          </span>
        </div>
      </div>
    </article>

    <div class="autocorrelation-layout">
      <article class="autocorrelation-panel">
        <h3>Lag strength</h3>
        <svg
          class="autocorrelation-chart"
          viewBox="0 0 760 320"
          role="img"
          aria-label="Autocorrelation strength for lags 1 through 24"
        >
          <line x1="44" x2="732" y1="260" y2="260" />
          <g
            v-for="(summary, index) in model.lagSummaries"
            :key="summary.lag"
            :transform="`translate(${54 + index * 28}, 0)`"
          >
            <rect
              :height="Math.max(2, (summary.score / chartScale) * 190)"
              width="18"
              x="0"
              :y="260 - Math.max(2, (summary.score / chartScale) * 190)"
              :style="{ fill: bandColor(summary.bandId) }"
              rx="5"
            />
            <text x="9" y="284">{{ summary.lag }}</text>
          </g>
        </svg>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Lag</TableHead>
                <TableHead>Overlap</TableHead>
                <TableHead>Number r</TableHead>
                <TableHead>Sum r</TableHead>
                <TableHead>Strongest signal</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow
                v-for="summary in model.lagSummaries.slice(0, 12)"
                :key="`lag-${summary.lag}`"
              >
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageOverlap, 2) }}</TableCell>
                <TableCell>{{ signed(summary.numberPresenceCorrelation) }}</TableCell>
                <TableCell>{{ signed(summary.sumCorrelation) }}</TableCell>
                <TableCell>{{ strongestSignal(summary) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>

      <article class="autocorrelation-panel">
        <h3>Latest draw autocorrelation profile</h3>
        <p class="autocorrelation-signature">
          {{ model.latestProfile.date ?? "Date unavailable" }} ·
          {{ model.latestProfile.signature }}
        </p>
        <div class="autocorrelation-latest-numbers">
          <div
            v-for="summary in model.latestProfile.numbers"
            :key="summary.number"
            :style="{ '--autocorrelation-color': bandColor(summary.bandId) }"
          >
            <strong>{{ summary.number }}</strong>
            <span>{{ summary.label }}</span>
            <small>
              lag {{ summary.strongestLag }} ·
              r {{ signed(summary.strongestCorrelation) }}
            </small>
          </div>
        </div>
        <dl class="autocorrelation-extremes">
          <div>
            <dt>Strongest positive presence lag</dt>
            <dd>
              {{ model.strongestPositiveLag?.lag ?? "n/a" }}
              <small>
                {{
                  model.strongestPositiveLag
                    ? signed(
                        model.strongestPositiveLag.numberPresenceCorrelation,
                      )
                    : ""
                }}
              </small>
            </dd>
          </div>
          <div>
            <dt>Strongest negative presence lag</dt>
            <dd>
              {{ model.strongestNegativeLag?.lag ?? "n/a" }}
              <small>
                {{
                  model.strongestNegativeLag
                    ? signed(
                        model.strongestNegativeLag.numberPresenceCorrelation,
                      )
                    : ""
                }}
              </small>
            </dd>
          </div>
        </dl>
      </article>
    </div>

    <div class="autocorrelation-layout">
      <article class="autocorrelation-panel">
        <h3>All lag metrics</h3>
        <div class="autocorrelation-table-wrap">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Lag</TableHead>
                <TableHead>Pairs</TableHead>
                <TableHead>Overlap Δ</TableHead>
                <TableHead>Doublet Δ</TableHead>
                <TableHead>Triplet Δ</TableHead>
                <TableHead>Presence r</TableHead>
                <TableHead>Sum r</TableHead>
                <TableHead>Odd r</TableHead>
                <TableHead>Low r</TableHead>
                <TableHead>Score</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow
                v-for="summary in model.lagSummaries"
                :key="`all-lag-${summary.lag}`"
              >
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ summary.pairCount }}</TableCell>
                <TableCell>{{ signed(summary.overlapDelta, 2) }}</TableCell>
                <TableCell>{{ signed(summary.doubletDelta) }}</TableCell>
                <TableCell>{{ signed(summary.tripletDelta) }}</TableCell>
                <TableCell>{{ signed(summary.numberPresenceCorrelation) }}</TableCell>
                <TableCell>{{ signed(summary.sumCorrelation) }}</TableCell>
                <TableCell>{{ signed(summary.oddCountCorrelation) }}</TableCell>
                <TableCell>{{ signed(summary.lowCountCorrelation) }}</TableCell>
                <TableCell>{{ decimal(summary.score) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>

      <article class="autocorrelation-panel">
        <h3>Number strongest lags</h3>
        <div class="autocorrelation-number-grid">
          <div
            v-for="summary in model.numberSummaries"
            :key="summary.number"
            :style="{ '--autocorrelation-color': bandColor(summary.bandId) }"
            :title="`${summary.label}; strongest lag ${summary.strongestLag}; r ${signed(summary.strongestCorrelation)}; appearances ${summary.appearances}`"
          >
            <strong>{{ summary.number }}</strong>
            <span>{{ summary.strongestLag }}</span>
          </div>
        </div>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Rank</TableHead>
                <TableHead>Number</TableHead>
                <TableHead>Lag</TableHead>
                <TableHead>r</TableHead>
                <TableHead>Appearances</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow
                v-for="summary in model.numberSummaries.slice(0, 12)"
                :key="`number-${summary.number}`"
              >
                <TableCell>{{ summary.rank }}</TableCell>
                <TableCell>{{ summary.number }}</TableCell>
                <TableCell>{{ summary.strongestLag }}</TableCell>
                <TableCell>{{ signed(summary.strongestCorrelation) }}</TableCell>
                <TableCell>{{ summary.appearances }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
    </div>

    <div class="autocorrelation-ranking-grid">
      <article class="autocorrelation-panel">
        <h3>Highest overlap lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Overlap</TableHead><TableHead>Delta</TableHead><TableHead>Rate</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topPositiveOverlap" :key="`oh-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageOverlap, 2) }}</TableCell>
                <TableCell>{{ signed(summary.overlapDelta, 2) }}</TableCell>
                <TableCell>{{ decimal(summary.overlapRate * 100, 1) }}%</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
      <article class="autocorrelation-panel">
        <h3>Lowest overlap lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Overlap</TableHead><TableHead>Delta</TableHead><TableHead>Rate</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topNegativeOverlap" :key="`ol-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageOverlap, 2) }}</TableCell>
                <TableCell>{{ signed(summary.overlapDelta, 2) }}</TableCell>
                <TableCell>{{ decimal(summary.overlapRate * 100, 1) }}%</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
      <article class="autocorrelation-panel">
        <h3>Highest pair-repeat lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Pairs</TableHead><TableHead>Delta</TableHead><TableHead>Expected</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topPositiveDoublets" :key="`dh-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageDoublets) }}</TableCell>
                <TableCell>{{ signed(summary.doubletDelta) }}</TableCell>
                <TableCell>{{ decimal(summary.expectedDoublets) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
      <article class="autocorrelation-panel">
        <h3>Lowest pair-repeat lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Pairs</TableHead><TableHead>Delta</TableHead><TableHead>Expected</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topNegativeDoublets" :key="`dl-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageDoublets) }}</TableCell>
                <TableCell>{{ signed(summary.doubletDelta) }}</TableCell>
                <TableCell>{{ decimal(summary.expectedDoublets) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
      <article class="autocorrelation-panel">
        <h3>Highest triplet-repeat lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Triplets</TableHead><TableHead>Delta</TableHead><TableHead>Expected</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topPositiveTriplets" :key="`th-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageTriplets) }}</TableCell>
                <TableCell>{{ signed(summary.tripletDelta) }}</TableCell>
                <TableCell>{{ decimal(summary.expectedTriplets) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
      <article class="autocorrelation-panel">
        <h3>Lowest triplet-repeat lags</h3>
        <div class="autocorrelation-table-wrap compact">
          <Table>
            <TableHeader>
              <TableRow><TableHead>Lag</TableHead><TableHead>Triplets</TableHead><TableHead>Delta</TableHead><TableHead>Expected</TableHead></TableRow>
            </TableHeader>
            <TableBody>
              <TableRow v-for="summary in topNegativeTriplets" :key="`tl-${summary.lag}`">
                <TableCell>{{ summary.lag }}</TableCell>
                <TableCell>{{ decimal(summary.averageTriplets) }}</TableCell>
                <TableCell>{{ signed(summary.tripletDelta) }}</TableCell>
                <TableCell>{{ decimal(summary.expectedTriplets) }}</TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>
      </article>
    </div>
  </section>
</template>
