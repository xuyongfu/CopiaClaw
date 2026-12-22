<template>
  <div class="page-header" :class="{ 'page-header--bordered': showBorder }">
    <div v-if="loading" class="page-header-loading-bar-wrapper">
      <div class="page-header-loading-bar"></div>
    </div>
    <div class="page-header-left">
      <h1 class="page-header-title">{{ title }}</h1>
      <nav v-if="tabs.length > 0" class="page-header-tabs" :aria-label="ariaLabel">
        <template v-for="item in tabs" :key="item.key">
          <RouterLink
            v-if="item.path"
            :to="item.path"
            class="tab-item"
            :class="{ active: activeKey === item.key }"
            @click="emitChange(item)"
          >
            {{ item.label }}
          </RouterLink>
          <button
            v-else
            type="button"
            class="tab-item"
            :class="{ active: activeKey === item.key }"
            @click="emitChange(item)"
          >
            {{ item.label }}
          </button>
        </template>
      </nav>
    </div>
    <div v-if="$slots.info || $slots.actions" class="page-header-right">
      <slot name="info" />
      <slot name="actions" />
    </div>
  </div>
</template>

<script setup>
import { RouterLink } from 'vue-router'

defineProps({
  title: { type: String, required: true },
  activeKey: { type: String, default: '' },
  tabs: { type: Array, default: () => [] },
  loading: { type: Boolean, default: false },
  showBorder: { type: Boolean, default: false },
  ariaLabel: { type: String, default: '视图切换' }
})

const emit = defineEmits(['update:activeKey', 'change'])

function emitChange(item) {
  emit('update:activeKey', item.key)
  emit('change', item)
}
</script>

<style scoped lang="less">
.page-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  height: 56px;
  padding: 0 var(--page-padding);
  background-color: var(--bg-surface-translucent);
  backdrop-filter: blur(16px) saturate(1.15);
  position: sticky;
  top: 0;
  z-index: 1000;
  box-shadow: 0 8px 24px color-mix(in srgb, var(--gray-1000) 5%, transparent);

  &--bordered {
    border-bottom: 1px solid var(--border-subtle);
  }
}

.page-header-left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.page-header-title {
  position: relative;
  margin: 0;
  padding-left: 14px;
  font-size: 17px;
  font-weight: 650;
  letter-spacing: 0.01em;
  color: var(--gray-1000);
  white-space: nowrap;

  &::before {
    content: '';
    position: absolute;
    left: 0;
    top: 50%;
    width: 3px;
    height: 18px;
    border-radius: 2px;
    background: var(--gradient-primary);
    box-shadow: 0 0 12px color-mix(in srgb, var(--main-500) 55%, transparent);
    transform: translateY(-50%);
  }
}

.page-header-tabs {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding-left: 14px;
  margin-left: 4px;
  border-left: 1px solid var(--border-subtle);
  height: 20px;
  line-height: 20px;
  flex-shrink: 0;
}

.tab-item {
  display: inline-flex;
  align-items: center;
  height: 32px;
  padding: 0 12px;
  border: 1px solid transparent;
  border-radius: 9px;
  background: transparent;
  color: var(--gray-600);
  font-size: 14px;
  font-weight: 500;
  line-height: 1;
  text-decoration: none;
  cursor: pointer;
  transition:
    background-color 0.2s ease,
    border-color 0.2s ease,
    color 0.2s ease,
    box-shadow 0.2s ease;

  &:hover {
    color: var(--main-600);
    background-color: color-mix(in srgb, var(--main-500) 8%, transparent);
  }

  &.active {
    color: var(--main-600);
    border-color: var(--border-strong);
    background: color-mix(in srgb, var(--main-500) 12%, transparent);
    box-shadow: 0 0 16px color-mix(in srgb, var(--main-500) 14%, transparent);
  }
}

.page-header-right {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}

.page-header-loading-bar-wrapper {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  z-index: 101;
  overflow: hidden;
  background: transparent;

  .page-header-loading-bar {
    height: 100%;
    background: var(--gradient-primary);
    width: 30%;
    position: absolute;
    animation: page-header-loading-bar-anim 1.5s infinite linear;
    box-shadow: 0 0 12px color-mix(in srgb, var(--main-500) 60%, transparent);
  }
}

@keyframes page-header-loading-bar-anim {
  0% {
    left: -30%;
  }
  100% {
    left: 100%;
  }
}
</style>
