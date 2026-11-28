<script setup lang="ts">
import AppDialog from "./AppDialog.vue";
import { Button as UiButton } from "@/components/ui/button";
import type { DatasetSelection } from "../types";

defineProps<{
  dataset: DatasetSelection;
}>();

defineEmits<{
  cancel: [];
  confirm: [];
}>();
</script>

<template>
  <AppDialog title="Trust this pickle file?" content-class="trust-dialog" :busy="false" @close="$emit('cancel')">
      <p class="eyebrow">Security confirmation</p>
      <h2 id="trust-title">Trust this pickle file?</h2>
      <p>
        Pickle files can execute Python code while loading. Continue only if you
        created this file or otherwise fully trust its source.
      </p>
      <dl>
        <div><dt>File</dt><dd>{{ dataset.name }}</dd></div>
        <div><dt>Size</dt><dd>{{ (dataset.sizeBytes / 1024).toFixed(1) }} KiB</dd></div>
        <div><dt>Location</dt><dd :title="dataset.path">{{ dataset.path }}</dd></div>
      </dl>
      <div class="dialog-actions">
        <UiButton variant="domain" class="button secondary" type="button" @click="$emit('cancel')">Cancel</UiButton>
        <UiButton variant="domain" class="button danger" type="button" @click="$emit('confirm')">
          I trust this file — analyze
        </UiButton>
      </div>
  </AppDialog>
</template>
