<template>
  <span
    class="agent-icon"
    :class="[`agent-icon--${preset.tone}`, { 'agent-icon--image': showImage }]"
    :style="rootStyle"
    :aria-hidden="decorative ? 'true' : undefined"
    :role="decorative ? undefined : 'img'"
    :aria-label="decorative ? undefined : resolvedAlt"
    :title="title || undefined"
  >
    <img
      v-if="showImage"
      :src="src"
      :alt="resolvedAlt"
      class="agent-icon__image"
      @error="handleImageError"
    />
    <component
      :is="iconComponent"
      v-else
      :size="iconSize"
      :stroke-width="1.9"
      class="agent-icon__glyph"
      aria-hidden="true"
    />
  </span>
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import {
  Bot,
  Boxes,
  BrainCircuit,
  Compass,
  Globe,
  ShieldCheck,
  Telescope
} from '@lucide/vue'
import { getAgentIconPreset } from '@/utils/agentIcon'

const ICON_COMPONENTS = {
  bot: Bot,
  telescope: Telescope,
  compass: Compass,
  'shield-check': ShieldCheck,
  globe: Globe,
  boxes: Boxes,
  'brain-circuit': BrainCircuit
}

const props = defineProps({
  agentId: { type: String, default: '' },
  slug: { type: String, default: '' },
  name: { type: String, default: '' },
  src: { type: String, default: '' },
  size: { type: [Number, String], default: 32 },
  shape: {
    type: String,
    default: 'rounded',
    validator: (value) => ['rounded', 'circle'].includes(value)
  },
  decorative: { type: Boolean, default: false },
  alt: { type: String, default: '' },
  title: { type: String, default: '' }
})

const imageFailed = ref(false)
watch(
  () => props.src,
  () => {
    imageFailed.value = false
  }
)

const preset = computed(() =>
  getAgentIconPreset({ agentId: props.agentId, slug: props.slug, name: props.name })
)
const iconComponent = computed(() => ICON_COMPONENTS[preset.value.iconName] || BrainCircuit)
const showImage = computed(() => Boolean(props.src) && !imageFailed.value)
const resolvedAlt = computed(() => props.alt || props.name || '智能体图标')

const numericSize = computed(() => {
  const parsed = typeof props.size === 'number' ? props.size : Number.parseFloat(props.size)
  return Number.isFinite(parsed) ? parsed : 32
})
const iconSize = computed(() => Math.max(12, Math.round(numericSize.value * 0.52)))
const rootStyle = computed(() => ({
  '--agent-icon-size':
    typeof props.size === 'number' ? `${props.size}px` : String(props.size || '32px'),
  '--agent-icon-radius':
    props.shape === 'circle' ? '50%' : `${Math.max(6, Math.round(numericSize.value * 0.26))}px`
}))

const handleImageError = () => {
  imageFailed.value = true
}
</script>

<style lang="less" scoped>
.agent-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  width: var(--agent-icon-size);
  height: var(--agent-icon-size);
  border: 1px solid color-mix(in srgb, var(--agent-icon-glow) 30%, transparent);
  border-radius: var(--agent-icon-radius);
  background: linear-gradient(
    145deg,
    color-mix(in srgb, var(--agent-icon-glow) 16%, var(--bg-surface)),
    color-mix(in srgb, var(--agent-icon-glow) 7%, var(--bg-surface))
  );
  color: var(--agent-icon-color);
  box-shadow:
    inset 0 1px 0 rgba(255, 255, 255, 0.22),
    0 4px 12px color-mix(in srgb, var(--agent-icon-glow) 16%, transparent);
  overflow: hidden;
  box-sizing: border-box;
}

.agent-icon--brand {
  --agent-icon-color: var(--main-color);
  --agent-icon-glow: var(--main-500);
}

.agent-icon--violet {
  --agent-icon-color: var(--chart-palette-5);
  --agent-icon-glow: var(--chart-palette-5);
}

.agent-icon--blue {
  --agent-icon-color: var(--chart-palette-6);
  --agent-icon-glow: var(--chart-palette-6);
}

.agent-icon--green {
  --agent-icon-color: var(--color-success-700);
  --agent-icon-glow: var(--color-success-500);
}

.agent-icon--amber {
  --agent-icon-color: var(--color-warning-700);
  --agent-icon-glow: var(--color-warning-500);
}

.agent-icon--cyan {
  --agent-icon-color: var(--chart-palette-8);
  --agent-icon-glow: var(--chart-palette-8);
}

.agent-icon--image {
  background: var(--bg-surface);
}

.agent-icon__glyph {
  display: block;
  flex-shrink: 0;
}

.agent-icon__image {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
}
</style>
