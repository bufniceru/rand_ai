<script setup lang="ts">
import { computed, ref } from "vue";
import AppDialog from "./AppDialog.vue";
import { Command, CommandInput, CommandList, CommandGroup, CommandItem } from "./ui/command";
import { filterApplicationCommands, type AppCommand } from "../lib/commands";

const props = defineProps<{ commands: readonly AppCommand[]; hasDataset: boolean }>();
const emit = defineEmits<{ cancel: []; execute: [commandId: string] }>();
const search = ref("");
const filteredCommands = computed(() => filterApplicationCommands(props.commands, search.value));
function disabledReason(command: AppCommand): string | null {
  return command.disabledReason({ hasDataset: props.hasDataset });
}
function execute(command: AppCommand) {
  if (!disabledReason(command)) emit("execute", command.id);
}
</script>

<template>
  <AppDialog title="Command Palette" description="Search and run application commands." content-class="app-command-dialog" @close="emit('cancel')">
    <Command :filter-function="() => true">
      <CommandInput v-model="search" placeholder="Type a command" aria-label="Search commands" />
      <CommandList aria-label="Available commands">
        <CommandGroup>
          <CommandItem v-for="command in filteredCommands" :key="command.id" :value="command.id"
            :disabled="Boolean(disabledReason(command))" @select="execute(command)">
            <span class="flex flex-col gap-1"><span><span class="text-muted-foreground">{{ command.category }} /</span> {{ command.title }}</span>
              <small v-if="disabledReason(command)" class="text-muted-foreground">{{ disabledReason(command) }}</small>
            </span>
          </CommandItem>
        </CommandGroup>
        <p v-if="filteredCommands.length === 0" class="p-6 text-center text-sm text-muted-foreground">No matching commands</p>
      </CommandList>
    </Command>
    <footer class="flex gap-4 border-t px-3 py-2 text-xs text-muted-foreground"><span>↑↓ Navigate</span><span>Enter Run</span><span>Esc Close</span></footer>
  </AppDialog>
</template>
