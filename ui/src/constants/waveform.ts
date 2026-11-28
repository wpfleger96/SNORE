// Zoom + cache tuning for the session-detail waveform charts.
export const MIN_ZOOM_WINDOW_SEC = 5 // flat floor for the visible window, all zoom paths
export const BASE_MAX_POINTS = 2000 // in-view density target per fetch
export const WINDOW_EXPANSION = 3 // fetch ±1 window-width around the visible span
export const MIN_INVIEW_POINTS = 1000 // density threshold for serving a window from cache
export const MAX_CACHED_CHUNKS = 16 // per-type LRU depth (excludes the full-night overview)
export const SERVER_MAX_POINTS = 10000 // must match the backend max_points le= bound
export const ZOOM_FETCH_DEBOUNCE_MS = 120 // coalesces a drag gesture's setScale burst into one zoom emit

// OSCAR's default leak redline (L/min); must match LEAK_REDLINE_LPM in src/snore/constants.py.
export const LEAK_REDLINE_LPM = 24

// Plot geometry shared by the waveform charts and the event lanes, so their plot areas line up in
// time: the y-axis (ticks plus its rotated title) and the right padding, in CSS pixels.
export const Y_AXIS_SIZE = 70
export const Y_AXIS_LABEL_SIZE = 30
export const PLOT_RIGHT_PADDING = 12
