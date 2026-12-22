<template>
  <div class="page-shoulder">
    <div class="page-shoulder-left">
      <a-input
        v-if="!$slots.search"
        v-model:value="searchModel"
        :placeholder="searchPlaceholder"
        allow-clear
        class="search-input"
      >
        <template #prefix><Search :size="14" class="text-muted" /></template>
      </a-input>
      <slot name="search" />
      <slot name="filters" />
    </div>
    <div v-if="$slots.actions" class="page-shoulder-right">
      <slot name="actions" />
    </div>
  </div>
</template>

<script setup>
import { Search } from '@lucide/vue'

const searchModel = defineModel('search', { type: String, default: '' })

defineProps({
  searchPlaceholder: { type: String, default: '搜索...' }
})
</script>

<style lang="less" scoped>
.page-shoulder {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 20px var(--page-padding) 6px;

  &-left {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  &-right {
    display: flex;
    align-items: center;
    gap: 10px;
  }
}

.search-input {
  width: 300px;
  display: flex;
  align-items: center;

  :deep(.ant-input-affix-wrapper) {
    height: 36px;
    padding: 0 12px;
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    background-color: var(--input-bg);

    &:hover {
      border-color: var(--border-strong);
    }

    &:focus,
    &.ant-input-affix-wrapper-focused {
      border-color: var(--border-glow);
      box-shadow: var(--focus-ring);
    }
  }

  :deep(.ant-input-prefix) {
    margin-right: 8px;
    color: var(--main-500);
  }

  :deep(.ant-input) {
    height: 100%;
    background-color: transparent;
  }
}

.text-muted {
  color: var(--main-500);
}
</style>
