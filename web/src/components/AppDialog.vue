<script setup lang="ts">
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "./ui/dialog";

withDefaults(defineProps<{ title: string; description?: string; contentClass?: string; busy?: boolean }>(), {
  description: "", busy: false,
});
const emit = defineEmits<{ close: [] }>();
const returnFocus = typeof document === "undefined" ? null : document.activeElement as HTMLElement | null;
function restoreFocus(event: Event) {
  event.preventDefault();
  if (returnFocus?.isConnected) returnFocus.focus();
}
</script>

<template>
  <Dialog :open="true" @update:open="!$event && !busy && emit('close')">
    <DialogContent :class="contentClass" :show-close-button="!busy"
      @escape-key-down="busy && $event.preventDefault()"
      @interact-outside="busy && $event.preventDefault()"
      @close-auto-focus="restoreFocus">
      <DialogTitle class="sr-only">{{ title }}</DialogTitle>
      <DialogDescription class="sr-only">{{ description || title }}</DialogDescription>
      <slot />
    </DialogContent>
  </Dialog>
</template>
