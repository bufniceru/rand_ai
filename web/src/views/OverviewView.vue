<script setup lang="ts">
import { Card as UiCard } from "@/components/ui/card";
import { computed } from "vue";
import DataTable from "../components/DataTable.vue";
import PlotlyChart from "../components/PlotlyChart.vue";
import { summaryLookup } from "../lib/figureBuilders";
import type { AnalysisPayload, FigureSpec } from "../types";

const props = defineProps<{
  analysis: AnalysisPayload;
  figures: Record<string, FigureSpec>;
}>();

const summary = computed(() => summaryLookup(props.analysis));
</script>

<template>
  <section class="workspace-view">
    <header class="view-header">
      <div>
        <p class="eyebrow">Dataset overview</p>
        <h2>Draw history at a glance</h2>
      </div>
      <p>Structure, composition, and combination coverage for the active dataset.</p>
    </header>
    <div class="metric-grid">
      <UiCard as="article" class="metric-card">
        <span>Draws</span>
        <strong>{{ analysis.dataset.drawCount.toLocaleString() }}</strong>
      </UiCard>
      <UiCard as="article" class="metric-card">
        <span>Unique combinations</span>
        <strong>{{ (summary.get("unique_combinations") ?? 0).toLocaleString() }}</strong>
      </UiCard>
      <UiCard as="article" class="metric-card">
        <span>Repeated draws</span>
        <strong>{{ (summary.get("repeated_draws") ?? 0).toLocaleString() }}</strong>
      </UiCard>
      <UiCard as="article" class="metric-card">
        <span>Heavy-analysis sample</span>
        <strong>{{ analysis.dataset.sampleSize.toLocaleString() }}</strong>
      </UiCard>
    </div>
    <div class="chart-grid">
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.draw_sum_distribution" /></UiCard>
      <UiCard as="article" class="chart-card"><PlotlyChart :figure="figures.draw_composition" /></UiCard>
    </div>
    <details class="table-card">
      <summary>Overview statistics · complete descriptive table</summary>
      <DataTable :table="analysis.tables.summary" :searchable="false" />
    </details>
  </section>
</template>
