<script setup lang="ts">
import type { HTMLAttributes } from "vue"
import { cn } from "@/lib/utils"

const props = defineProps<{
  as?: string
  class?: HTMLAttributes["class"]
}>()
</script>

<template>
  <component :is="as ?? 'div'"
    data-slot="card"
    :class="
      cn(
        'bg-card text-card-foreground flex flex-col gap-3 rounded-lg border p-4 shadow-xs',
        props.class,
      )
    "
  >
    <slot />
  </component>
</template>
