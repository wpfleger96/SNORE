<template>
    <section v-if="segments.length" class="section-card">
        <h2>Sessions</h2>
        <div class="session-bar">
            <RouterLink
                v-for="seg in segments"
                :key="`${seg.span.session_id}:${seg.span.start}`"
                :to="`/sessions/${seg.span.session_id}`"
                class="segment"
                :class="{ alt: seg.alt }"
                :style="{ left: `${seg.left}%`, width: `${seg.width}%` }"
                :title="`${formatDateTimeSeconds(seg.span.start)} – ${formatDateTimeSeconds(seg.span.end)}`"
            >
                <span class="label">{{ formatHoursMinutes(seg.span.duration_seconds) }}</span>
            </RouterLink>
        </div>
    </section>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { formatDateTimeSeconds, parseLocalDate } from '@/utils/formatting'
import type { MaskOnSpan } from '@/types'

// OSCAR's session bar (sessionbar.cpp:263-309): each mask-on span placed across the night, labelled
// with its length. Neighbouring sessions alternate shade so adjacent spans stay distinguishable.
const props = defineProps<{ spans?: MaskOnSpan[] | null }>()

const segments = computed(() => {
    const spans = props.spans ?? []
    if (!spans.length) return []
    const times = spans.map((s) => [
        parseLocalDate(s.start).getTime(),
        parseLocalDate(s.end).getTime(),
    ])
    const first = Math.min(...times.map(([start]) => start))
    const total = Math.max(...times.map(([, end]) => end)) - first || 1
    const sessionIds = [...new Set(spans.map((s) => s.session_id))]
    return spans.map((span, i) => ({
        span,
        left: ((times[i][0] - first) / total) * 100,
        width: ((times[i][1] - times[i][0]) / total) * 100,
        alt: sessionIds.indexOf(span.session_id) % 2 === 1,
    }))
})

function formatHoursMinutes(secs: number): string {
    return `${Math.floor(secs / 3600)}h ${Math.floor((secs % 3600) / 60)}m`
}
</script>

<style scoped>
.session-bar {
    position: relative;
    min-height: var(--tap-target);
    border: 1px solid var(--border);
    border-radius: 0.25rem;
    overflow: hidden;
}

.segment {
    position: absolute;
    top: 0;
    bottom: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    background: var(--primary);
    color: var(--primary-foreground);
    border-right: 1px solid var(--background);
    container-type: inline-size;
}

.segment.alt {
    opacity: 0.65;
}

.label {
    font-size: 0.75rem;
    white-space: nowrap;
}

/* Like OSCAR, a segment too narrow for its length shows none rather than a clipped one. */
@container (max-width: 3.5rem) {
    .label {
        display: none;
    }
}
</style>
