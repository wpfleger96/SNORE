/** Conversions between what the journal API stores and what the user sees and types. */

export type WeightUnit = 'kg' | 'lb'
export type HeightUnit = 'cm' | 'in'

const KG_PER_LB = 0.45359237
const CM_PER_IN = 2.54

export function kgToDisplay(kg: number, unit: WeightUnit): number {
    return unit === 'lb' ? kg / KG_PER_LB : kg
}

export function displayToKg(value: number, unit: WeightUnit): number {
    return unit === 'lb' ? value * KG_PER_LB : value
}

export function cmToDisplay(cm: number, unit: HeightUnit): number {
    return unit === 'in' ? cm / CM_PER_IN : cm
}

export function displayToCm(value: number, unit: HeightUnit): number {
    return unit === 'in' ? value * CM_PER_IN : value
}

/** Rounds to one decimal for an input field. */
export function oneDecimal(value: number): number {
    return Math.round(value * 10) / 10
}

/** Feeling is stored 0-100 and shown 0-10.0, as OSCAR's default mode does. */
export function feelingToDisplay(stored: number): number {
    return stored / 10
}

export function displayToFeeling(shown: number): number {
    return Math.round(shown * 10)
}

/** Adds seconds to a device wall-clock timestamp (no zone), keeping it zone-free. */
export function addSecondsToWallClock(wallClock: string, seconds: number): string {
    const ms = Date.parse(`${wallClock.slice(0, 19)}Z`) + Math.round(seconds) * 1000
    return new Date(ms).toISOString().slice(0, 19)
}

/** A moment as the browser's local wall-clock time, with no zone. */
export function localWallClock(moment: Date): string {
    const localMs = moment.getTime() - moment.getTimezoneOffset() * 60_000
    return new Date(localMs).toISOString().slice(0, 19)
}

/** The HH:MM:SS part of a device wall-clock timestamp. */
export function wallClockTime(wallClock: string): string {
    return wallClock.slice(11, 19)
}
