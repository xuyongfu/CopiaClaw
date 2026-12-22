<template>
  <component
    :is="clickable ? 'button' : 'article'"
    :type="clickable ? 'button' : undefined"
    class="dashboard-metric-card"
    :class="[`tone-${tone}`, { compact }]"
    :aria-label="clickable ? ariaLabel || `${label} ${value}` : undefined"
    @click="clickable && $emit('click')"
  >
    <div class="dashboard-metric-content">
      <div v-if="icon" class="dashboard-metric-icon">
        <component :is="icon" class="dashboard-metric-icon-svg" aria-hidden="true" />
      </div>
      <div class="dashboard-metric-body">
        <div class="dashboard-metric-value">{{ value ?? 0 }}</div>
        <div class="dashboard-metric-label-row">
          <span class="dashboard-metric-label">{{ label }}</span>
          <span v-if="$slots.meta" class="dashboard-metric-meta"><slot name="meta" /></span>
        </div>
      </div>
    </div>
  </component>
</template>

<script setup>
defineProps({
  icon: {
    type: [Object, Function],
    default: null
  },
  value: {
    type: [String, Number],
    default: 0
  },
  label: {
    type: String,
    required: true
  },
  tone: {
    type: String,
    default: 'neutral',
    validator: (value) =>
      ['primary', 'success', 'info', 'warning', 'accent', 'neutral'].includes(value)
  },
  compact: {
    type: Boolean,
    default: false
  },
  clickable: {
    type: Boolean,
    default: false
  },
  ariaLabel: {
    type: String,
    default: ''
  }
})

defineEmits(['click'])
</script>

<style lang="less">
.dashboard-metric-card {
  --metric-color: var(--gray-700);
  --metric-surface: var(--gray-50);

  position: relative;
  display: block;
  width: 100%;
  min-width: 0;
  padding: 18px;
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  background: var(--bg-panel-gradient);
  color: inherit;
  text-align: left;
  overflow: hidden;
  box-shadow: var(--shadow-1);
  transition:
    border-color 0.2s ease,
    background 0.2s ease,
    box-shadow 0.2s ease;

  &::before {
    content: '';
    position: absolute;
    top: 0;
    left: 16px;
    right: 16px;
    height: 2px;
    border-radius: 0 0 4px 4px;
    background: linear-gradient(90deg, transparent, var(--metric-color), transparent);
    opacity: 0.85;
  }

  &.compact {
    padding: 10px;
  }

  &:hover {
    outline: none;
    border-color: var(--border-strong);
    background: color-mix(in srgb, var(--main-500) 5%, var(--bg-surface));
    box-shadow: var(--shadow-2), var(--glow-soft);
  }

  &:focus-visible {
    outline: 2px solid var(--main-color);
    outline-offset: 2px;
  }

  &.tone-primary {
    --metric-color: var(--main-color);
    --metric-surface: var(--color-primary-50);
  }

  &.tone-success {
    --metric-color: var(--color-success-700);
    --metric-surface: var(--color-success-50);
  }

  &.tone-info {
    --metric-color: var(--color-info-700);
    --metric-surface: var(--color-info-50);
  }

  &.tone-warning {
    --metric-color: var(--color-warning-700);
    --metric-surface: var(--color-warning-50);
  }

  &.tone-accent {
    --metric-color: var(--color-accent-700);
    --metric-surface: var(--color-accent-50);
  }
}

.dashboard-metric-content {
  display: flex;
  min-width: 0;
  align-items: center;
  gap: 12px;
}

.dashboard-metric-icon {
  display: inline-flex;
  width: 38px;
  height: 38px;
  flex: 0 0 38px;
  align-items: center;
  justify-content: center;
  border-radius: 10px;
  background: color-mix(in srgb, var(--metric-color) 12%, var(--bg-surface));
  border: 1px solid color-mix(in srgb, var(--metric-color) 24%, transparent);
  color: var(--metric-color);
  box-shadow: 0 0 18px color-mix(in srgb, var(--metric-color) 18%, transparent);
}

.dashboard-metric-icon-svg {
  width: 18px;
  height: 18px;
}

.dashboard-metric-body {
  min-width: 0;
  flex: 1;
}

.dashboard-metric-value {
  overflow: hidden;
  color: var(--gray-1000);
  font-size: 24px;
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  line-height: 1.1;
  text-shadow: 0 0 18px color-mix(in srgb, var(--metric-color) 22%, transparent);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.dashboard-metric-label-row {
  display: flex;
  min-width: 0;
  align-items: baseline;
  gap: 6px;
  margin-top: 5px;
}

.dashboard-metric-label,
.dashboard-metric-meta {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.dashboard-metric-label {
  color: var(--gray-600);
  font-size: 12px;
  font-weight: 500;
}

.dashboard-metric-meta {
  color: var(--gray-500);
  font-size: 11px;
}

.compact .dashboard-metric-value {
  font-size: 18px;
}

.compact .dashboard-metric-label {
  font-size: 10px;
}

.compact .dashboard-metric-content {
  gap: 9px;
}

.compact .dashboard-metric-icon {
  width: 28px;
  height: 28px;
  flex-basis: 28px;
}

.compact .dashboard-metric-icon-svg {
  width: 15px;
  height: 15px;
}

.compact .dashboard-metric-label-row {
  margin-top: 2px;
}
</style>
