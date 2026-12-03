<script lang="ts">
  import { CLASS_META } from '../lib/featureMeta';
  import type { BeanClass } from '../lib/types';

  interface Props {
    label: BeanClass;
    confidence?: number;
    size?: 'sm' | 'md';
  }

  let { label, confidence, size = 'md' }: Props = $props();

  const meta = $derived(CLASS_META[label] ?? CLASS_META.Premium);
</script>

<span
  class="inline-flex items-center gap-1.5 rounded-full border font-medium leading-none {size === 'sm'
    ? 'px-2.5 py-1 text-xs'
    : 'px-3 py-1 text-xs'}"
  style="background-color: {meta.pillBgHex}; color: {meta.textHex}; border-color: {meta.borderHex};"
>
  <span
    class="inline-block h-1.5 w-1.5 rounded-full shrink-0"
    style="background-color: {meta.hexRaw};"
    aria-hidden="true"
  ></span>
  <span>{meta.label}</span>
  {#if confidence !== undefined}
    <span class="tabular-nums opacity-85">
      {(confidence * 100).toFixed(1)}%
    </span>
  {/if}
</span>
