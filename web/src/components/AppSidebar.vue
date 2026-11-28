<script setup lang="ts">
import { computed } from "vue";
import { Activity, ChartColumn, Circle, Clock, Database, Dices, FileClock, FolderOpen, Grid2X2, Layers, Sparkles, Ticket, Waypoints } from "@lucide/vue";
import {
  Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarGroupLabel,
  SidebarHeader, SidebarMenu, SidebarMenuButton, SidebarMenuItem,
  SidebarMenuSub, SidebarMenuSubButton, SidebarMenuSubItem, useSidebar,
} from "./ui/sidebar";
import type { ViewId, WorkspaceTabId } from "../types";

const props = defineProps<{
  hasDataset: boolean;
  tabs: { id: WorkspaceTabId; label: string }[];
  views: { id: ViewId; label: string }[];
  activeWorkspace: WorkspaceTabId;
  activeView: ViewId;
  loading: boolean;
  stale: boolean;
  datasetName?: string;
}>();
const emit = defineEmits<{
  workspace: [id: WorkspaceTabId];
  view: [id: ViewId];
  openDataset: [];
}>();
const { open, setOpen, isMobile, setOpenMobile } = useSidebar();
const icons = { statistics: ChartColumn, "last-seen": Clock, circle: Circle,
  "last-seen-gap": Activity, "last-seen-space": Waypoints, predictions: Sparkles,
  "draw-portfolio": Ticket, "possible-draw": Dices, "draw-history": FileClock };
const visibleTabs = computed(() => props.hasDataset ? props.tabs : []);
function selectWorkspace(id: WorkspaceTabId) {
  emit("workspace", id);
  if (id === "statistics" && !open.value) setOpen(true);
  if (isMobile.value && id !== "statistics") setOpenMobile(false);
}
function selectView(id: ViewId) {
  emit("view", id);
  if (isMobile.value) setOpenMobile(false);
}
</script>

<template>
  <Sidebar collapsible="icon" aria-label="Application navigation">
    <SidebarHeader class="h-16 justify-center border-b px-3">
      <div class="flex items-center gap-3 overflow-hidden">
        <div class="flex size-8 shrink-0 items-center justify-center rounded-md bg-primary text-primary-foreground"><Grid2X2 class="size-4" /></div>
        <div class="min-w-0 group-data-[collapsible=icon]:hidden"><strong class="block text-sm">Rand AI</strong><span class="text-xs text-muted-foreground">Draw intelligence</span></div>
      </div>
    </SidebarHeader>
    <SidebarContent>
      <SidebarGroup>
        <SidebarGroupLabel>Workspace</SidebarGroupLabel>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton tooltip="Open dataset" :disabled="loading" @click="emit('openDataset')"><FolderOpen /><span>Open dataset</span></SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem v-for="tab in visibleTabs" :key="tab.id">
            <SidebarMenuButton :tooltip="tab.label" :is-active="activeWorkspace === tab.id" :aria-current="activeWorkspace === tab.id ? 'page' : undefined" :disabled="loading" @click="selectWorkspace(tab.id)">
              <component :is="icons[tab.id] ?? Layers" /><span>{{ tab.label }}</span>
              <span v-if="tab.id === 'statistics' && stale" class="ml-auto size-1.5 rounded-full bg-amber-500" aria-label="Analysis needs refresh" />
            </SidebarMenuButton>
            <SidebarMenuSub v-if="tab.id === 'statistics' && activeWorkspace === 'statistics'" aria-label="Statistics reports">
              <SidebarMenuSubItem v-for="view in views" :key="view.id">
                <SidebarMenuSubButton as="button" type="button" :is-active="activeView === view.id" :aria-current="activeView === view.id ? 'page' : undefined" :disabled="loading" @click="selectView(view.id)"><span>{{ view.label }}</span></SidebarMenuSubButton>
              </SidebarMenuSubItem>
            </SidebarMenuSub>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarGroup>
    </SidebarContent>
    <SidebarFooter class="border-t p-3">
      <div class="flex items-center gap-2 overflow-hidden text-xs text-muted-foreground" :title="datasetName"><Database class="size-4 shrink-0" /><span class="truncate group-data-[collapsible=icon]:hidden">{{ datasetName ?? 'No dataset open' }}</span></div>
    </SidebarFooter>
  </Sidebar>
</template>
