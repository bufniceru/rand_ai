<script setup lang="ts">
import type { AcceptableValue } from "reka-ui"
import type { HTMLAttributes } from "vue"
import { cloneVNode, useSlots, type VNode } from "vue"
import { ChevronDownIcon } from "@lucide/vue"
import { useVModel } from "@vueuse/core"
import { cn } from "@/lib/utils"

defineOptions({
  inheritAttrs: false,
})

const props = defineProps<{ modelValue?: AcceptableValue | AcceptableValue[], class?: HTMLAttributes["class"] }>()

const emit = defineEmits<{
  "update:modelValue": [value: AcceptableValue]
}>()

const modelValue = useVModel(props, "modelValue", emit, {
  passive: false,
  defaultValue: "",
})

const slots = useSlots()
// Vue's SSR select transform cannot see options passed through a slot.
// Mark selected options explicitly so SSR and the native control agree.
function renderOptions(nodes: VNode[]): VNode[] {
  return nodes.map(node => {
    const copy = cloneVNode(node)
    if (node.type === "option") {
      const value = node.props && "value" in node.props ? node.props.value : node.children
      const selected = Array.isArray(modelValue.value)
        ? modelValue.value.some(item => item === value)
        : modelValue.value === value
      copy.props = { ...copy.props, selected }
    } else if (Array.isArray(node.children)) {
      copy.children = renderOptions(node.children as VNode[])
    }
    return copy
  })
}
const Options = () => renderOptions(slots.default?.() ?? [])
</script>

<template>
  <div
    class="group/native-select relative w-fit has-[select:disabled]:opacity-50"
    data-slot="native-select-wrapper"
  >
    <select
      v-bind="$attrs"
      v-model="modelValue"
      data-slot="native-select"
      :class="cn(
        'border-input placeholder:text-muted-foreground selection:bg-primary selection:text-primary-foreground dark:bg-input/30 dark:hover:bg-input/50 h-9 w-full min-w-0 appearance-none rounded-md border bg-transparent px-3 py-2 pr-9 text-sm shadow-xs transition-[color,box-shadow] outline-none disabled:pointer-events-none disabled:cursor-not-allowed',
        'focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-3',
        'aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40 aria-invalid:border-destructive',
        props.class,
      )"
    >
      <Options />
    </select>
    <ChevronDownIcon
      class="text-muted-foreground pointer-events-none absolute top-1/2 right-3.5 size-4 -translate-y-1/2 opacity-50 select-none"
      aria-hidden="true"
      data-slot="native-select-icon"
    />
  </div>
</template>
