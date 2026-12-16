import { describe, expect, it } from 'vitest'
import {
    addSecondsToWallClock,
    cmToDisplay,
    displayToCm,
    displayToFeeling,
    displayToKg,
    feelingToDisplay,
    kgToDisplay,
    oneDecimal,
} from '@/utils/journal'

describe('journal conversions', () => {
    it('test_feeling_slider_value_stored_times_ten', () => {
        expect(displayToFeeling(7.3)).toBe(73)
        expect(displayToFeeling(0)).toBe(0)
        expect(displayToFeeling(10)).toBe(100)
        expect(feelingToDisplay(73)).toBe(7.3)
    })

    it('test_weight_round_trips_through_pounds', () => {
        expect(oneDecimal(kgToDisplay(80, 'lb'))).toBe(176.4)
        expect(displayToKg(176.37, 'lb')).toBeCloseTo(80, 2)
        expect(kgToDisplay(80, 'kg')).toBe(80)
    })

    it('test_height_round_trips_through_inches', () => {
        expect(cmToDisplay(177.8, 'in')).toBeCloseTo(70, 6)
        expect(displayToCm(70, 'in')).toBeCloseTo(177.8, 6)
        expect(displayToCm(180, 'cm')).toBe(180)
    })

    it('test_wall_clock_offset_crosses_midnight_without_zone', () => {
        expect(addSecondsToWallClock('2026-03-01T23:30:00', 3600)).toBe('2026-03-02T00:30:00')
        expect(addSecondsToWallClock('2026-03-01T23:30:00.250000', 1.4)).toBe('2026-03-01T23:30:01')
    })
})
