// The parameter-frame renderer - picovox_train/dsynth.py's source-filter synthesizer in JavaScript, for the browser and Node.
// It renders frames of the parameter set (picovox_train/params.py, lib/params.js) at any sample rate, streaming: frames are
// pushed as they're predicted, and blocks of samples are delivered as soon as they're final.
//
//     import {render} from './lib/render.js';
//     const samples = render(frames, {'sampleRate': 44100, 'seed': 1});   // frames: arrays of parameter values
//
//     const renderer = createRenderer({'sampleRate': 44100, 'onBlock': (block) => play(block)});
//     renderer.push(frames); ...; renderer.end();
//
// The algorithm is picovox_train/dsynth.py's (with its counter-based noise, lib/rng.js) - the noise sample for sample,
// the voicing to within about 1e-5 (SNR over 100 dB), so it renders what the voice was trained to hear:
//
// - Voicing - harmonic synthesis: each frame's complex harmonic amplitudes are the voicing amplitude times the LF
//   pulse's Fourier coefficients (lib/lf.js, interpolated in Rd), the source shelf, and the vocal tract's response
//   at k * F0 (the Klatt cascade's filters at the 44.1 kHz reference rate, as analytic frequency responses), tapered near
//   the Nyquist frequency. Their sum over the glottal phase is a frame's one period of voicing - computed once per frame
//   as a table (an inverse FFT, two frames' at once, about 4 points a harmonic, each harmonic divided by the cubic
//   B-spline's response so the B-spline interpolation passes it unchanged) and read at the phase with cubic B-spline
//   interpolation, rather than summed for every sample; the frames' values are interpolated linearly, and the phase
//   carries the jitter (a Gaussian per cycle) and the shimmer (Gaussians interpolated across each cycle).
// - Noise - white noise scaled per sample by its level (ah, af interpolated; the aspiration also modulated by the
//   glottal cycle), filtered in the frequency domain: Hann frames of noiseFftSize samples, hop a quarter of that,
//   each spectrum multiplied by the filters' magnitudes (the spectral shapes - a real biquad's squared magnitude is a
//   cosine polynomial, so the tract and the high-pass need no complex arithmetic) at the frame's interpolated
//   parameters, transformed back as a real signal (half the spectrum, a half-size transform), overlap-added and
//   normalized by the windows' squared sum.
//
// It's written for JavaScript engines without a JIT too (an iPhone's Safari can run without one, interpreting every
// operation): few operations per sample - each frame's values loaded once for its samples, the buffers read and
// written directly, and the noise draws inline.

import {
    DB_NAMES, EQ_BAND_COUNT, EQ_HIGH_HZ, EQ_LOW_HZ, F0_MIN, FLOOR_DB, FRAME_RATE, HARMONIC_TAPER_END,
    HARMONIC_TAPER_START, HIGHER_POLES, HIGHER_POLE_BANDWIDTH, HIGHER_POLE_BANDWIDTH_STEP, HIGHER_POLE_SPACING,
    LF_HARMONICS, LF_RD_MAX, LF_RD_MIN, LF_RD_STEP, NAMES, NOISE_MODULATION, REF_RATE, SHELF_HZ
} from './params.js';
import {LF_RD_COUNT, lfHarmonics} from './lf.js';
import {STREAM_ASPIRATION, STREAM_FRICATION, STREAM_JITTER, STREAM_SHIMMER, gaussAt, streamSeed} from './rng.js';
import {fft} from './fft.js';


// The parameter indexes
const IX = Object.fromEntries(NAMES.map((name, ix) => [name, ix]));
const IX_F0 = IX.f0;
const IX_JITTER = IX.jitter;
const IX_RD = IX.rd;
const IX_SHIMMER = IX.shimmer;
const IX_AV = IX.av;
const IX_AH = IX.ah;
const IX_AF = IX.af;
const DB_SET = new Set(DB_NAMES);

// The voicing tables' points per harmonic (at least - a power of 2)
const OVERSAMPLE = 4;


// The voicing tables' prefilters by table size (createRenderer's frameTable) - for its harmonics, size / OVERSAMPLE at most
const prefilters = new Map();

// The Gaussian draws' scale (rng.js gaussAt)
const SQRT_HALF = Math.sqrt(0.5);

// Voicing below this linear amplitude (FLOOR_DB + 10 dB) is skipped
const VOICING_MIN = 10 ** ((FLOOR_DB + 10) / 20);


// The noise STFT size for a sample rate - the power of two at or above 16 ms
export function noiseFftSize(sampleRate) {
    return 2 ** Math.ceil(Math.log2(sampleRate * 0.016));
}


// The number of samples a sequence of frames renders
export function sampleCount(frameCount, sampleRate) {
    return Math.max(0, Math.floor((frameCount - 1) * sampleRate / FRAME_RATE));
}


// A frame's first sample - the least sample index whose frame (Math.floor(index * FRAME_RATE / sampleRate), as the
// samples compute it) is at least frame: from just before the boundary, stepped to it (0 for a frame at or before 0)
function frameStart(frame, sampleRate) {
    let index = Math.max(0, Math.ceil(frame * sampleRate / FRAME_RATE) - 1);
    while (Math.floor(index * FRAME_RATE / sampleRate) < frame) {
        index++;
    }
    return index;
}


// A frame (an array of parameter values in parameter order - any values after them ignored) as a Float64Array
function frameValues(frame) {
    const values = new Float64Array(NAMES.length);
    for (let ix = 0; ix < NAMES.length; ix++) {
        values[ix] = frame[ix];
    }
    return values;
}


// Parameter values with the levels as linear amplitudes (the interpolable form)
function linearValues(values) {
    const linear = new Float64Array(values.length);
    for (let ix = 0; ix < values.length; ix++) {
        linear[ix] = DB_SET.has(NAMES[ix]) ? 10 ** (values[ix] / 20) : values[ix];
    }
    return linear;
}


// A resonator's coefficients (Klatt's, at the reference rate) - [A, B, C]
function resonator(center, bandwidth) {
    const radius = Math.exp(-Math.PI * bandwidth / REF_RATE);
    const coefC = -radius * radius;
    const coefB = 2 * radius * Math.cos(2 * Math.PI * center / REF_RATE);
    return [1 - coefB - coefC, coefB, coefC];
}


// A biquad's complex response at (cos w, sin w, cos 2w, sin 2w) - returns the real part; the imaginary part is left in
// biquadIm (no allocation - these run per harmonic and per noise bin)
let biquadIm = 0;
function biquad(coefs, cos1, sin1, cos2, sin2) {
    // (indexed reads - array destructuring is about 10% slower in this per-harmonic, per-bin path)
    /* simple-esm-lint-disable prefer-destructuring */
    const b0 = coefs[0];
    const b1 = coefs[1];
    const b2 = coefs[2];
    const a1 = coefs[3];
    const a2 = coefs[4];
    /* simple-esm-lint-enable prefer-destructuring */
    const numRe = b0 + b1 * cos1 + b2 * cos2;
    const numIm = -(b1 * sin1 + b2 * sin2);
    const denRe = 1 + a1 * cos1 + a2 * cos2;
    const denIm = -(a1 * sin1 + a2 * sin2);
    const den = denRe * denRe + denIm * denIm;
    biquadIm = (numIm * denRe - numRe * denIm) / den;
    return (numRe * denRe + numIm * denIm) / den;
}


// The source shelf's biquad coefficients (a high shelf at SHELF_HZ)
function shelfCoefficients(gainDb) {
    const amp = 10 ** (gainDb / 40);
    const w0 = 2 * Math.PI * SHELF_HZ / REF_RATE;
    const alpha = Math.sin(w0) / 2 * Math.sqrt(2);
    const cos = Math.cos(w0);
    const sqrtA = 2 * Math.sqrt(amp) * alpha;
    const a0 = (amp + 1) - (amp - 1) * cos + sqrtA;
    return [
        amp * ((amp + 1) + (amp - 1) * cos + sqrtA) / a0, -2 * amp * ((amp - 1) + (amp + 1) * cos) / a0,
        amp * ((amp + 1) + (amp - 1) * cos - sqrtA) / a0, 2 * ((amp - 1) - (amp + 1) * cos) / a0,
        ((amp + 1) - (amp - 1) * cos - sqrtA) / a0
    ];
}


// The frication bandpass's coefficients
function bandpassCoefficients(center, bandwidth) {
    const w0 = 2 * Math.PI * Math.min(center, 0.45 * REF_RATE) / REF_RATE;
    const alpha = Math.sin(w0) / (2 * Math.max(0.3, center / bandwidth));
    const a0 = 1 + alpha;
    return [alpha / a0, 0, -alpha / a0, -2 * Math.cos(w0) / a0, (1 - alpha) / a0];
}


// The frication high-pass's coefficients
function highpassCoefficients(cutoff) {
    const w0 = 2 * Math.PI * Math.min(cutoff, 0.45 * REF_RATE) / REF_RATE;
    const alpha = Math.sin(w0) / Math.sqrt(2);
    const cos = Math.cos(w0);
    const a0 = 1 + alpha;
    return [(1 + cos) / 2 / a0, -(1 + cos) / a0, (1 + cos) / 2 / a0, -2 * cos / a0, (1 - alpha) / a0];
}


// The formants' (frequency, bandwidth) parameter indexes, and the tract's pole count
const FORMANT_IX = [1, 2, 3, 4, 5, 6].map((kx) => [IX[`f${kx}`], IX[`b${kx}`]]);
const POLE_COUNT = FORMANT_IX.length + 1 + HIGHER_POLES;


// A frame's filters (from linear parameter values) - the tract's poles (their B and C coefficients) and zero, the
// shelf, and the frication filter
function frameFilters(linear) {
    const poleB = new Float64Array(POLE_COUNT);
    const poleC = new Float64Array(POLE_COUNT);
    let pole = 0;
    let gain = 1;
    const addPole = ([coefA, coefB, coefC]) => {
        gain *= coefA;
        poleB[pole] = coefB;
        poleC[pole] = coefC;
        pole++;
    };
    const zero = resonator(linear[IX.fnz], linear[IX.bnz]);
    gain /= zero[0];
    for (const [frequencyIx, bandwidthIx] of FORMANT_IX) {
        addPole(resonator(linear[frequencyIx], linear[bandwidthIx]));
    }
    addPole(resonator(linear[IX.fnp], linear[IX.bnp]));
    for (let kx = 1; kx <= HIGHER_POLES; kx++) {
        const bandwidth = HIGHER_POLE_BANDWIDTH + HIGHER_POLE_BANDWIDTH_STEP * (kx - 1);
        addPole(resonator(linear[IX.f6] * (1 + kx * HIGHER_POLE_SPACING), bandwidth));
    }
    return {
        poleB, poleC, zero, gain, 'shelf': shelfCoefficients(linear[IX.shelf]),
        'bp1': bandpassCoefficients(linear[IX.fp1], linear[IX.bp1]), 'bp2': bandpassCoefficients(linear[IX.fp2], linear[IX.bp2]),
        'hp': highpassCoefficients(linear[IX.fhp])
    };
}


// The tract's complex response at (cos w, sin w) of the reference rate - returns the real part; the imaginary part is
// left in tractIm
let tractIm = 0;
function tractResponse(filters, cos1, sin1) {
    const cos2 = 2 * cos1 * cos1 - 1;
    const sin2 = 2 * sin1 * cos1;
    // The product of the poles' denominators 1 - B e^-jw - C e^-2jw
    let prodRe = 1;
    let prodIm = 0;
    const {poleB, poleC} = filters;
    for (let pole = 0; pole < POLE_COUNT; pole++) {
        const coefB = poleB[pole];
        const coefC = poleC[pole];
        const denRe = 1 - coefB * cos1 - coefC * cos2;
        const denIm = coefB * sin1 + coefC * sin2;
        const nextRe = prodRe * denRe - prodIm * denIm;
        prodIm = prodRe * denIm + prodIm * denRe;
        prodRe = nextRe;
    }
    // (indexed reads, as in biquad)
    /* simple-esm-lint-disable prefer-destructuring */
    const zeroB = filters.zero[1];
    const zeroC = filters.zero[2];
    /* simple-esm-lint-enable prefer-destructuring */
    const zeroRe = 1 - zeroB * cos1 - zeroC * cos2;
    const zeroIm = zeroB * sin1 + zeroC * sin2;
    // gain * zero / product
    const prodAbs = prodRe * prodRe + prodIm * prodIm;
    const re = (zeroRe * prodRe + zeroIm * prodIm) / prodAbs;
    tractIm = filters.gain * ((zeroIm * prodRe - zeroRe * prodIm) / prodAbs);
    return filters.gain * re;
}


// The harmonic taper at a frequency for a sample rate
function harmonicTaper(frequency, sampleRate) {
    const start = HARMONIC_TAPER_START * sampleRate;
    if (frequency <= start) {
        return 1;
    }
    const end = HARMONIC_TAPER_END * sampleRate;
    const position = Math.max(0, Math.min(1, (frequency - start) / (end - start)));
    return 0.5 + 0.5 * Math.cos(Math.PI * position);
}


// The channel equalizer's bands' spacing, in log frequency
const EQ_STEP = Math.log(EQ_HIGH_HZ / EQ_LOW_HZ) / (EQ_BAND_COUNT - 1);


// The channel equalizer's linear gain at a frequency, for gains eq (dB, EQ_BAND_COUNT of them) - 1 if eq is null
function eqGain(eq, frequency) {
    if (eq === null) {
        return 1;
    }
    const position = Math.max(0, Math.min(EQ_BAND_COUNT - 1, Math.log(Math.max(1, frequency) / EQ_LOW_HZ) / EQ_STEP));
    const low = Math.min(EQ_BAND_COUNT - 2, Math.floor(position));
    const weight = position - low;
    return 10 ** ((eq[low] * (1 - weight) + eq[low + 1] * weight) / 20);
}


// A frame's complex harmonic amplitudes - {re, im} Float64Arrays indexed by harmonic number (1 ... count)
function harmonicAmplitudes(linear, filters, sampleRate, eq) {
    const av = linear[IX.av];
    const f0 = Math.max(F0_MIN, linear[IX.f0]);
    const count = av <= VOICING_MIN ? 0 : Math.min(LF_HARMONICS - 1, Math.floor(HARMONIC_TAPER_END * sampleRate / f0));
    const re = new Float64Array(count + 1);
    const im = new Float64Array(count + 1);
    if (count === 0) {
        return {re, im, count};
    }

    // The LF coefficients, interpolated in Rd
    const grid = (Math.max(LF_RD_MIN, Math.min(LF_RD_MAX, linear[IX.rd])) - LF_RD_MIN) / LF_RD_STEP;
    const low = Math.max(0, Math.min(LF_RD_COUNT - 2, Math.floor(grid)));
    const weight = grid - low;
    const rowLow = lfHarmonics(low);
    const rowHigh = lfHarmonics(low + 1);
    for (let kx = 1; kx <= count; kx++) {
        const frequency = kx * f0;
        const omega = 2 * Math.PI * frequency / REF_RATE;
        const cos1 = Math.cos(omega);
        const sin1 = Math.sin(omega);
        const tractRe = tractResponse(filters, cos1, sin1);
        const tractImag = tractIm;
        const shelfRe = biquad(filters.shelf, cos1, sin1, 2 * cos1 * cos1 - 1, 2 * sin1 * cos1);
        const shelfIm = biquadIm;
        const scale = 2 * av * harmonicTaper(frequency, sampleRate) * eqGain(eq, frequency);
        const filterRe = scale * (tractRe * shelfRe - tractImag * shelfIm);
        const filterIm = scale * (tractRe * shelfIm + tractImag * shelfRe);
        const sourceRe = rowLow.re[kx] * (1 - weight) + rowHigh.re[kx] * weight;
        const sourceIm = rowLow.im[kx] * (1 - weight) + rowHigh.im[kx] * weight;
        re[kx] = sourceRe * filterRe - sourceIm * filterIm;
        im[kx] = sourceRe * filterIm + sourceIm * filterRe;
    }
    return {re, im, count};
}


// A growable sample buffer addressed by absolute sample index, trimmable from the front
class SampleBuffer {
    constructor() {
        this.data = new Float64Array(8192);
        this.base = 0;
    }

    ensure(index) {
        if (index - this.base >= this.data.length) {
            const data = new Float64Array(Math.max(2 * this.data.length, index - this.base + 1));
            data.set(this.data);
            this.data = data;
        }
    }

    // Drop the samples before an index
    trim(index) {
        const drop = index - this.base;
        if (drop > 65536) {
            this.data.copyWithin(0, drop);
            this.data.fill(0, this.data.length - drop);
            this.base = index;
        }
    }
}


// Create a streaming renderer - push(frames) lists of frames (arrays of parameter values) as they come, then end().
// Blocks of up to blockSize samples (Float32Array) go to onBlock as soon as they're final. end() returns the total
// sample count. eq is the optional channel equalizer's gains (dB, EQ_BAND_COUNT of them - picovox_train/params.py).
export function createRenderer({sampleRate = 44100, seed = 1, onBlock = null, blockSize = 2048, eq = null} = {}) {
    const fftSize = noiseFftSize(sampleRate);
    const hop = fftSize / 4;
    const half = fftSize / 2;
    const noiseScale = Math.sqrt(sampleRate / REF_RATE);
    const seeds = {
        'aspiration': streamSeed(seed, STREAM_ASPIRATION), 'frication': streamSeed(seed, STREAM_FRICATION),
        'jitter': streamSeed(seed, STREAM_JITTER), 'shimmer': streamSeed(seed, STREAM_SHIMMER)
    };
    const window = new Float64Array(fftSize);
    for (let ix = 0; ix < fftSize; ix++) {
        window[ix] = 0.5 - 0.5 * Math.cos(2 * Math.PI * ix / fftSize);
    }
    // The noise frequency bins' (cos w, sin w) at the reference rate, and the aspiration lowpass's magnitude
    const binCount = half + 1;
    const binCos = new Float64Array(binCount);
    const binSin = new Float64Array(binCount);
    const aspirationShape = new Float64Array(binCount);
    const binEq = new Float64Array(binCount);
    const binCos2 = new Float64Array(binCount);
    const aspirationScale = new Float64Array(binCount);
    for (let bin = 0; bin < binCount; bin++) {
        const omega = 2 * Math.PI * (bin * sampleRate / fftSize) / REF_RATE;
        binCos[bin] = Math.cos(omega);
        binSin[bin] = Math.sin(omega);
        aspirationShape[bin] = 0.5 / Math.sqrt(1.25 - binCos[bin]);
        binEq[bin] = eqGain(eq, bin * sampleRate / fftSize);
        binCos2[bin] = 2 * binCos[bin] * binCos[bin] - 1;
        aspirationScale[bin] = binEq[bin] * aspirationShape[bin];
    }

    // The frames (values and linear values), and per-frame harmonic amplitudes, by absolute frame index
    const frames = [];
    const linears = [];
    let frameBase = 0;
    const amplitudes = new Map();
    const frameAmplitudes = (index) => {
        if (!amplitudes.has(index)) {
            const linear = linears[index - frameBase];
            amplitudes.set(index, harmonicAmplitudes(linear, frameFilters(linear), sampleRate, eq));
        }
        return amplitudes.get(index);
    };

    // The frames' voicing tables - one period of each frame's voicing (the harmonics' sum over the glottal phase) at
    // size points (a power of 2, about 4 times the harmonics; 3 points of wrap - one before, two after - for the cubic
    // interpolation), two frames' at once from one inverse FFT (frame 2n's the real part, 2n + 1's the imaginary)
    const tables = new Map();
    const frameTable = (index) => {
        if (!tables.has(index)) {
            const first = index - (index & 1);
            const ampFirst = frameAmplitudes(first);
            const ampSecond = first + 1 < frameBase + frames.length ? frameAmplitudes(first + 1) : {'count': 0};
            const count = Math.max(ampFirst.count, ampSecond.count);
            if (count === 0) {
                tables.set(first, null);
                tables.set(first + 1, null);
            } else {
                let size = 32;
                while (size < OVERSAMPLE * count) {
                    size *= 2;
                }
                // (each harmonic divided by the cubic B-spline's response at its frequency, sinc^4 - the interpolation
                // then passes it unchanged - and by 6, the basis's scale)
                let prefilter = prefilters.get(size);
                if (prefilter === undefined) {
                    prefilter = new Float64Array(size / OVERSAMPLE + 1);
                    for (let kx = 1; kx < prefilter.length; kx++) {
                        const angle = Math.PI * kx / size;
                        prefilter[kx] = 1 / (6 * (Math.sin(angle) / angle) ** 4);
                    }
                    prefilters.set(size, prefilter);
                }
                // Hermitian spectra (each table real): H[k] = X[k] / 2, H[size - k] = conj(X[k]) / 2; packed as
                // H1 + i H2, so the inverse transform is t1 + i t2
                const specRe = new Float64Array(size);
                const specIm = new Float64Array(size);
                const firstCount = ampFirst.count;
                const firstRe = ampFirst.re;
                const firstIm = ampFirst.im;
                for (let kx = 1; kx <= firstCount; kx++) {
                    const scale = 0.5 * prefilter[kx];
                    const valueRe = scale * firstRe[kx];
                    const valueIm = scale * firstIm[kx];
                    specRe[kx] += valueRe;
                    specIm[kx] += valueIm;
                    specRe[size - kx] += valueRe;
                    specIm[size - kx] -= valueIm;
                }
                const secondCount = ampSecond.count;
                const secondRe = ampSecond.re;
                const secondIm = ampSecond.im;
                for (let kx = 1; kx <= secondCount; kx++) {
                    // i H2: i (a + ib) / 2 = (-b + ia) / 2 at k; i (a - ib) / 2 = (b + ia) / 2 at size - k
                    const scale = 0.5 * prefilter[kx];
                    const valueRe = scale * secondRe[kx];
                    const valueIm = scale * secondIm[kx];
                    specRe[kx] -= valueIm;
                    specIm[kx] += valueRe;
                    specRe[size - kx] += valueIm;
                    specIm[size - kx] += valueRe;
                }
                fft(specRe, specIm, true);
                const tableFirst = new Float64Array(size + 3);
                const tableSecond = new Float64Array(size + 3);
                tableFirst.set(specRe, 1);
                tableSecond.set(specIm, 1);
                for (const table of [tableFirst, tableSecond]) {
                    [table[0], table[size + 1], table[size + 2]] = [table[size], table[1], table[2]];
                }
                tables.set(first, ampFirst.count > 0 ? {size, 'table': tableFirst} : null);
                tables.set(first + 1, ampSecond.count > 0 ? {size, 'table': tableSecond} : null);
            }
        }
        return tables.get(index);
    };

    // The generation state
    const voicing = new SampleBuffer();
    const aspiration = new SampleBuffer();
    const frication = new SampleBuffer();
    const noiseOut = new SampleBuffer();
    let generated = 0;
    let phase0 = 0;
    let phase = 0;
    let noiseFrames = 0;
    let emitted = 0;
    let total = null;
    let block = new Float32Array(blockSize);
    let blockLength = 0;

    // Generate the voicing and noise inputs of samples [start, end) - frame by frame, each frame's values loaded once,
    // the buffers written directly, the noise draws inline (rng.js gaussAt's arithmetic exactly)
    const generateSamples = (start, end) => {
        voicing.ensure(end - 1);
        aspiration.ensure(end - 1);
        frication.ensure(end - 1);
        const voicingData = voicing.data;
        const aspirationData = aspiration.data;
        const fricationData = frication.data;
        const voicingBase = voicing.base;
        const aspirationBase = aspiration.base;
        const fricationBase = frication.base;
        const aspirationSeed = seeds.aspiration;
        const fricationSeed = seeds.frication;

        // (the phases in locals for the loop - a closure's variables are slower without a JIT - and the cycles' draws:
        // each is a function of its cycle's number, gaussAt, so a call draws its first cycle's again)
        let localPhase0 = phase0;
        let localPhase = phase;
        let jitterCycle = -1;
        let jitterDraw = 0;
        let shimmerCycle = -1;
        let shimmerDrawA = 0;
        let shimmerDrawB = 0;
        let index = start;
        while (index < end) {
            const frameIndex = Math.floor(index * FRAME_RATE / sampleRate);
            const stop = Math.min(end, Math.max(index + 1, frameStart(frameIndex + 1, sampleRate)));
            const valuesA = frames[frameIndex - frameBase];
            const valuesB = frames[frameIndex + 1 - frameBase];
            const linearA = linears[frameIndex - frameBase];
            const linearB = linears[frameIndex + 1 - frameBase];
            const f0A = valuesA[IX_F0];
            const f0B = valuesB[IX_F0];
            const jitterA = valuesA[IX_JITTER];
            const jitterB = valuesB[IX_JITTER];
            const rdA = valuesA[IX_RD];
            const rdB = valuesB[IX_RD];
            const shimmerA = linearA[IX_SHIMMER];
            const shimmerB = linearB[IX_SHIMMER];
            const avA = linearA[IX_AV];
            const avB = linearB[IX_AV];
            const ahA = linearA[IX_AH];
            const ahB = linearB[IX_AH];
            const afA = linearA[IX_AF];
            const afB = linearB[IX_AF];
            const entryA = frameTable(frameIndex);
            const entryB = frameTable(frameIndex + 1);
            const tableA = entryA === null ? null : entryA.table;
            const tableB = entryB === null ? null : entryB.table;
            const sizeA = entryA === null ? 0 : entryA.size;
            const sizeB = entryB === null ? 0 : entryB.size;
            const voiced = entryA !== null || entryB !== null;
            for (; index < stop; index++) {
                const position = index * FRAME_RATE / sampleRate;
                const weight = position - frameIndex;
                const weightRest = 1 - weight;
                const f0 = Math.max(F0_MIN, f0A * weightRest + f0B * weight);
                const jitter = jitterA * weightRest + jitterB * weight;
                const rd = rdA * weightRest + rdB * weight;

                // The glottal cycle - jitter by the unperturbed phase's cycle, shimmer and the open phase (lf.py
                // open_fraction) by the perturbed phase's
                const cycle0 = Math.floor(localPhase0);
                if (cycle0 !== jitterCycle) {
                    jitterCycle = cycle0;
                    jitterDraw = gaussAt(seeds.jitter, cycle0);
                }
                const frequency = f0 / Math.max(0.5, 1 + jitter * jitterDraw);
                const cycle = Math.floor(localPhase);
                const fraction = localPhase - cycle;
                if (cycle !== shimmerCycle) {
                    shimmerCycle = cycle;
                    shimmerDrawA = gaussAt(seeds.shimmer, cycle);
                    shimmerDrawB = gaussAt(seeds.shimmer, cycle + 1);
                }
                const shimmerDraw = shimmerDrawA * (1 - fraction) + shimmerDrawB * fraction;
                const isOpen = fraction < Math.min(0.95, 0.45 + 0.17 * rd);
                localPhase0 += f0 / sampleRate;
                localPhase += frequency / sampleRate;

                // The harmonics, the amplitudes interpolated between the frames
                let sum = 0;
                if (voiced) {
                    // Each frame's table at the phase - cubic B-spline interpolation of the four points around it (the
                    // basis's 1/6 is in the table's prefilter)
                    let sumA = 0;
                    let sumB = 0;
                    if (tableA !== null) {
                        const point = fraction * sizeA;
                        const base = Math.floor(point);
                        const tt = point - base;
                        const tt2 = tt * tt;
                        const tt3 = tt2 * tt;
                        const rest = 1 - tt;
                        sumA = rest * rest * rest * tableA[base] + (3 * tt3 - 6 * tt2 + 4) * tableA[base + 1] +
                            (3 * (tt + tt2 - tt3) + 1) * tableA[base + 2] + tt3 * tableA[base + 3];
                    }
                    if (tableB !== null) {
                        const point = fraction * sizeB;
                        const base = Math.floor(point);
                        const tt = point - base;
                        const tt2 = tt * tt;
                        const tt3 = tt2 * tt;
                        const rest = 1 - tt;
                        sumB = rest * rest * rest * tableB[base] + (3 * tt3 - 6 * tt2 + 4) * tableB[base + 1] +
                            (3 * (tt + tt2 - tt3) + 1) * tableB[base + 2] + tt3 * tableB[base + 3];
                    }
                    const shimmerAmount = shimmerA * weightRest + shimmerB * weight;
                    sum = (sumA * weightRest + sumB * weight) * Math.max(0, 1 + shimmerAmount * shimmerDraw);
                }
                voicingData[index - voicingBase] = sum;

                // The noise inputs - the aspiration pulsing with the glottal cycle; two Gaussian draws, each the sum of
                // six uniform hashes (rng.js gaussAt and uniformAt, inline)
                const av = avA * weightRest + avB * weight;
                const modulation = isOpen ? 1 : 1 - NOISE_MODULATION * Math.min(1, 2 * av);
                const ah = ahA * weightRest + ahB * weight;
                const af = afA * weightRest + afB * weight;
                // (the draws' counters (n + 1) * 0x6D2B79F5 mod 2^32 by addition; the six 32-bit values summed exactly,
                // then scaled once - the same as six scaled values summed)
                let counter = Math.imul((index * 6 + 1) >>> 0, 0x6D2B79F5);
                let sumAspiration = 0;
                let sumFrication = 0;
                for (let offset = 0; offset < 6; offset++) {
                    let mixed = (aspirationSeed + counter) >>> 0;
                    mixed = Math.imul(mixed ^ (mixed >>> 15), mixed | 1);
                    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
                    sumAspiration += (mixed ^ (mixed >>> 14)) >>> 0;
                    let mixedF = (fricationSeed + counter) >>> 0;
                    mixedF = Math.imul(mixedF ^ (mixedF >>> 15), mixedF | 1);
                    mixedF ^= mixedF + Math.imul(mixedF ^ (mixedF >>> 7), mixedF | 61);
                    sumFrication += (mixedF ^ (mixedF >>> 14)) >>> 0;
                    counter = (counter + 0x6D2B79F5) | 0;
                }
                aspirationData[index - aspirationBase] = (sumAspiration / 4294967296 - 3) / SQRT_HALF * noiseScale * ah * modulation;
                fricationData[index - fricationBase] = (sumFrication / 4294967296 - 3) / SQRT_HALF * noiseScale * af;
            }
        }
        phase0 = localPhase0;
        phase = localPhase;
    };

    // Filter one noise frame and overlap-add it
    const re = new Float64Array(fftSize);
    const im = new Float64Array(fftSize);
    // (the filtered spectrum's lower half - the rest mirrors it, the output being real - and the half-size transform's
    // input and output, with its twiddles e^(2 pi i k / fftSize))
    const outRe = new Float64Array(half + 1);
    const outIm = new Float64Array(half + 1);
    const halfRe = new Float64Array(half);
    const halfIm = new Float64Array(half);
    const halfCos = new Float64Array(half);
    const halfSin = new Float64Array(half);
    for (let bin = 0; bin < half; bin++) {
        halfCos[bin] = Math.cos(2 * Math.PI * bin / fftSize);
        halfSin[bin] = Math.sin(2 * Math.PI * bin / fftSize);
    }
    const gainAspiration = new Float64Array(binCount);
    const gainFrication = new Float64Array(binCount);
    const noiseLinear = new Float64Array(NAMES.length);
    // (the poles' squared-magnitude coefficients, taken eight poles at a time - padded to a multiple of eight with poles
    // whose factor is one, k0 = 1, which a frame never sets)
    const paddedPoles = 8 * Math.ceil(POLE_COUNT / 8);
    const poleK0 = new Float64Array(paddedPoles).fill(1);
    const poleK1 = new Float64Array(paddedPoles);
    const poleK2 = new Float64Array(paddedPoles);
    const inverseSize = 1 / fftSize;
    const filterNoiseFrame = (frameNumber, frameCount) => {
        // The parameters at the frame's center
        const position = frameNumber * hop * FRAME_RATE / sampleRate;
        const frameIndex = Math.max(0, Math.min(frameCount - 2, Math.floor(position)));
        const weight = Math.max(0, Math.min(1, position - frameIndex));
        const linearA = linears[frameIndex - frameBase];
        const linearB = linears[Math.min(frameIndex + 1, frameCount - 1) - frameBase];
        const linear = noiseLinear;
        for (let ix = 0; ix < NAMES.length; ix++) {
            linear[ix] = linearA[ix] * (1 - weight) + linearB[ix] * weight;
        }
        const filters = frameFilters(linear);

        // The windowed noise - aspiration (real) and frication (imaginary) in one transform
        const start = frameNumber * hop - half;
        let energyAspiration = 0;
        let energyFrication = 0;
        const aspirationData = aspiration.data;
        const fricationData = frication.data;
        const aspirationBase = aspiration.base;
        const fricationBase = frication.base;
        // (the frame's samples in the audio - zeros before its start and past its end; every sample of a noise frame is
        // generated before it's filtered, and kept until it's emitted)
        const first = Math.max(0, -start);
        const stop = total === null ? fftSize : Math.min(fftSize, total - start);
        const aspirationOffset = start - aspirationBase;
        const fricationOffset = start - fricationBase;
        re.fill(0, 0, first);
        im.fill(0, 0, first);
        for (let ix = first; ix < stop; ix++) {
            const windowValue = window[ix];
            const aValue = aspirationData[aspirationOffset + ix] * windowValue;
            const fValue = fricationData[fricationOffset + ix] * windowValue;
            re[ix] = aValue;
            im[ix] = fValue;
            energyAspiration += aValue * aValue;
            energyFrication += fValue * fValue;
        }
        re.fill(0, stop);
        im.fill(0, stop);
        // Silent noise (below about -100 dB) isn't filtered
        const hasAspiration = energyAspiration > 1e-10 * fftSize;
        const hasFrication = energyFrication > 1e-10 * fftSize;
        if (!hasAspiration && !hasFrication) {
            return;
        }
        fft(re, im);

        // The filters' magnitudes (the spectral shapes - the levels are in the noise) per bin. A real biquad's squared
        // magnitude is k0 + k1 cos w + k2 cos 2w, so the tract (its poles and zero) and the high-pass need no complex
        // arithmetic; the bandpasses' responses are complex (they're summed)
        if (hasAspiration) {
            const {poleB, poleC, zero} = filters;
            for (let pole = 0; pole < POLE_COUNT; pole++) {
                const coefB = poleB[pole];
                const coefC = poleC[pole];
                poleK0[pole] = 1 + coefB * coefB + coefC * coefC;
                poleK1[pole] = 2 * coefB * (coefC - 1);
                poleK2[pole] = -2 * coefC;
            }
            const [, zeroB, zeroC] = zero;
            const zeroK0 = 1 + zeroB * zeroB + zeroC * zeroC;
            const zeroK1 = 2 * zeroB * (zeroC - 1);
            const zeroK2 = -2 * zeroC;
            const gain = Math.abs(filters.gain);

            // Each bin's product of the poles' factors, in the poles' order (in its gain) - eight poles' coefficients in
            // locals a pass over the bins
            gainAspiration.fill(1);
            for (let pole = 0; pole < paddedPoles; pole += 8) {
                const k00 = poleK0[pole], k10 = poleK1[pole], k20 = poleK2[pole];
                const k01 = poleK0[pole + 1], k11 = poleK1[pole + 1], k21 = poleK2[pole + 1];
                const k02 = poleK0[pole + 2], k12 = poleK1[pole + 2], k22 = poleK2[pole + 2];
                const k03 = poleK0[pole + 3], k13 = poleK1[pole + 3], k23 = poleK2[pole + 3];
                const k04 = poleK0[pole + 4], k14 = poleK1[pole + 4], k24 = poleK2[pole + 4];
                const k05 = poleK0[pole + 5], k15 = poleK1[pole + 5], k25 = poleK2[pole + 5];
                const k06 = poleK0[pole + 6], k16 = poleK1[pole + 6], k26 = poleK2[pole + 6];
                const k07 = poleK0[pole + 7], k17 = poleK1[pole + 7], k27 = poleK2[pole + 7];
                for (let bin = 0; bin < binCount; bin++) {
                    const cos1 = binCos[bin];
                    const cos2 = binCos2[bin];
                    gainAspiration[bin] = gainAspiration[bin] * (k00 + k10 * cos1 + k20 * cos2) * (k01 + k11 * cos1 + k21 * cos2) *
                        (k02 + k12 * cos1 + k22 * cos2) * (k03 + k13 * cos1 + k23 * cos2) * (k04 + k14 * cos1 + k24 * cos2) *
                        (k05 + k15 * cos1 + k25 * cos2) * (k06 + k16 * cos1 + k26 * cos2) * (k07 + k17 * cos1 + k27 * cos2);
                }
            }
            for (let bin = 0; bin < binCount; bin++) {
                const numerator = zeroK0 + zeroK1 * binCos[bin] + zeroK2 * binCos2[bin];
                gainAspiration[bin] = aspirationScale[bin] * gain * Math.sqrt(numerator / gainAspiration[bin]);
            }
        } else {
            gainAspiration.fill(0);
        }
        if (hasFrication) {
            const [b10, b11, b12, a11, a12] = filters.bp1;
            const [b20, b21, b22, a21, a22] = filters.bp2;
            const [h0, h1, h2, ha1, ha2] = filters.hp;
            const hpN0 = h0 * h0 + h1 * h1 + h2 * h2;
            const hpN1 = 2 * (h0 * h1 + h1 * h2);
            const hpN2 = 2 * h0 * h2;
            const hpD0 = 1 + ha1 * ha1 + ha2 * ha2;
            const hpD1 = 2 * (ha1 + ha1 * ha2);
            const hpD2 = 2 * ha2;
            const ab = linear[IX.ab];
            const ap1 = linear[IX.ap1];
            const ap2 = linear[IX.ap2];
            for (let bin = 0; bin < binCount; bin++) {
                const cos1 = binCos[bin];
                const sin1 = binSin[bin];
                const cos2 = 2 * cos1 * cos1 - 1;
                const sin2 = 2 * sin1 * cos1;
                // (a biquad's response (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2) at z = e^jw)
                const n1Re = b10 + b11 * cos1 + b12 * cos2;
                const n1Im = -(b11 * sin1 + b12 * sin2);
                const d1Re = 1 + a11 * cos1 + a12 * cos2;
                const d1Im = -(a11 * sin1 + a12 * sin2);
                const d1 = d1Re * d1Re + d1Im * d1Im;
                const bp1Re = (n1Re * d1Re + n1Im * d1Im) / d1;
                const bp1Im = (n1Im * d1Re - n1Re * d1Im) / d1;
                const n2Re = b20 + b21 * cos1 + b22 * cos2;
                const n2Im = -(b21 * sin1 + b22 * sin2);
                const d2Re = 1 + a21 * cos1 + a22 * cos2;
                const d2Im = -(a21 * sin1 + a22 * sin2);
                const d2 = d2Re * d2Re + d2Im * d2Im;
                const bp2Re = (n2Re * d2Re + n2Im * d2Im) / d2;
                const bp2Im = (n2Im * d2Re - n2Re * d2Im) / d2;
                const sumRe = ab + ap1 * (bp1Re * bp1Re - bp1Im * bp1Im) + ap2 * (bp2Re * bp2Re - bp2Im * bp2Im);
                const sumIm = ap1 * 2 * bp1Re * bp1Im + ap2 * 2 * bp2Re * bp2Im;
                const highpass = (hpN0 + hpN1 * cos1 + hpN2 * cos2) / (hpD0 + hpD1 * cos1 + hpD2 * cos2);
                gainFrication[bin] = binEq[bin] * Math.sqrt(sumRe * sumRe + sumIm * sumIm) * highpass;
            }
        } else {
            gainFrication.fill(0);
        }

        // Separate the two spectra (Xa = (Z[k] + Z*[N-k]) / 2, Xf = (Z[k] - Z*[N-k]) / 2j), filter, and recombine
        // - the lower half (bins 0 to half); the upper half is its mirror (Y[N - k] = conj(Y[k]): the output is real)
        for (let bin = 0; bin <= half; bin++) {
            const mirror = (fftSize - bin) % fftSize;
            const binRe = re[bin];
            const binIm = im[bin];
            const mirrorRe = re[mirror];
            const mirrorIm = im[mirror];
            const gainA = gainAspiration[bin];
            const gainF = gainFrication[bin];
            const aRe = 0.5 * (binRe + mirrorRe);
            const aIm = 0.5 * (binIm - mirrorIm);
            const fRe = 0.5 * (binIm + mirrorIm);
            const fIm = -0.5 * (binRe - mirrorRe);
            outRe[bin] = gainA * aRe + gainF * fRe;
            outIm[bin] = gainA * aIm + gainF * fIm;
        }

        // The real inverse transform in a half-size complex one: the even samples are the inverse of Y[k] + Y[k + N/2],
        // the odd ones of (Y[k] - Y[k + N/2]) e^(2 pi i k / N) - packed as its real and imaginary parts (Y[k + N/2] is
        // conj(Y[N/2 - k]))
        for (let bin = 0; bin < half; bin++) {
            const yRe = outRe[bin];
            const yIm = outIm[bin];
            const hiRe = outRe[half - bin];
            const hiIm = -outIm[half - bin];
            const evenRe = yRe + hiRe;
            const evenIm = yIm + hiIm;
            const diffRe = yRe - hiRe;
            const diffIm = yIm - hiIm;
            const cos = halfCos[bin];
            const sin = halfSin[bin];
            const oddRe = diffRe * cos - diffIm * sin;
            const oddIm = diffRe * sin + diffIm * cos;
            halfRe[bin] = evenRe - oddIm;
            halfIm[bin] = evenIm + oddRe;
        }
        fft(halfRe, halfIm, true);
        noiseOut.ensure(start + fftSize - 1);
        const outData = noiseOut.data;
        const outBase = start - noiseOut.base;
        // (the division by the size - a power of two - as a product with its inverse: the same value, exactly)
        for (let ix = 0, even = 0; ix < half; ix++, even += 2) {
            const outIx = outBase + even;
            outData[outIx] += halfRe[ix] * inverseSize * window[even];
            outData[outIx + 1] += halfIm[ix] * inverseSize * window[even + 1];
        }
    };

    // The windows' squared sum at a sample, over the noise frames 0 ... frameLimit - 1
    const windowSum = (index, frameLimit) => {
        let sum = 0;
        const first = Math.max(0, Math.floor((index - half) / hop) + 1);
        const last = Math.min(frameLimit - 1, Math.floor((index + half) / hop));
        for (let frameNumber = first; frameNumber <= last; frameNumber++) {
            const offset = index - frameNumber * hop + half;
            if (offset >= 0 && offset < fftSize) {
                sum += window[offset] * window[offset];
            }
        }
        return sum;
    };

    // The windows' squared sum in the steady state (every noise frame over a sample present) by the sample's offset in a hop
    // - windowSum's terms in its order
    const steadySum = new Float64Array(hop);
    for (let offset = 0; offset < hop; offset++) {
        steadySum[offset] = windowSum(fftSize + offset, Number.MAX_SAFE_INTEGER);
    }

    // Deliver final samples in blocks
    const emit = (until, frameLimit) => {
        const noiseData = noiseOut.data;
        const noiseBase = noiseOut.base;
        const voicingData = voicing.data;
        const voicingBase = voicing.base;
        // (the steady state: every frame over the sample - from frame 1 to below frameLimit)
        const steadyEnd = frameLimit === Number.MAX_SAFE_INTEGER ? Infinity : (frameLimit - 1) * hop - half;
        for (; emitted < until; emitted++) {
            const noiseOffset = emitted - noiseBase;
            const noiseValue = noiseOffset >= 0 && noiseOffset < noiseData.length ? noiseData[noiseOffset] : 0;
            const voicingValue = voicingData[emitted - voicingBase];
            const sum = emitted >= half && emitted < steadyEnd ? steadySum[emitted % hop] : windowSum(emitted, frameLimit);
            const noise = noiseValue / Math.max(1e-3, sum);
            block[blockLength++] = voicingValue + noise;
            if (blockLength === blockSize) {
                if (onBlock !== null) {
                    onBlock(block);
                }
                block = new Float32Array(blockSize);
                blockLength = 0;
            }
        }
        // Drop what's no longer needed
        const keep = Math.max(0, emitted - fftSize);
        for (const buffer of [voicing, aspiration, frication, noiseOut]) {
            buffer.trim(keep);
        }
        const keepFrame = Math.max(0, Math.floor(Math.min(generated, noiseFrames * hop) * FRAME_RATE / sampleRate) - 2);
        if (keepFrame - frameBase > 1024) {
            frames.splice(0, keepFrame - frameBase);
            linears.splice(0, keepFrame - frameBase);
            for (const key of amplitudes.keys()) {
                if (key < keepFrame) {
                    amplitudes.delete(key);
                }
            }
            for (const key of tables.keys()) {
                if (key < keepFrame - 1) {
                    tables.delete(key);
                }
            }
            frameBase = keepFrame;
        }
    };

    // Advance as far as the frames so far allow
    const advance = () => {
        const frameCount = frameBase + frames.length;
        // (the samples whose next two frames are known - those before frame frameCount - 2: a frame's voicing table is
        // made with its pair's, so both are pushed first - the same tables however the frames are pushed)
        const until = Math.max(generated, frameStart(frameCount - 2, sampleRate));
        if (until > generated) {
            generateSamples(generated, until);
            generated = until;
        }
        while (noiseFrames * hop + half <= generated) {
            filterNoiseFrame(noiseFrames, frameCount);
            noiseFrames++;
        }
        // A sample is final when every noise frame over it is done
        const finalUntil = Math.max(0, noiseFrames * hop - half);
        emit(Math.min(finalUntil, generated), Number.MAX_SAFE_INTEGER);
    };

    return {
        // Push a list of frames (an empty one pushes none)
        push(pushed) {
            for (const frame of pushed) {
                const values = frameValues(frame);
                frames.push(values);
                linears.push(linearValues(values));
            }
            if (total === null) {
                advance();
            }
        },

        // Finish - render the rest and deliver the last block; returns the total sample count
        end() {
            // (push generated every sample but those of the last frames - up to the last frame, where the total ends)
            const frameCount = frameBase + frames.length;
            total = sampleCount(frameCount, sampleRate);
            if (total > generated) {
                generateSamples(generated, total);
                generated = total;
            }
            const noiseFrameCount = total > 0 ? Math.floor(total / hop) + 1 : 0;
            for (; noiseFrames < noiseFrameCount; noiseFrames++) {
                filterNoiseFrame(noiseFrames, frameCount);
            }
            emit(total, noiseFrameCount);
            if (blockLength > 0 && onBlock !== null) {
                onBlock(block.subarray(0, blockLength));
            }
            blockLength = 0;
            return total;
        }
    };
}


// Join blocks of samples into one Float32Array
export function concatBlocks(blocks) {
    const out = new Float32Array(blocks.reduce((sum, block) => sum + block.length, 0));
    let offset = 0;
    for (const block of blocks) {
        out.set(block, offset);
        offset += block.length;
    }
    return out;
}


// Render frames (arrays of parameter values) to a Float32Array
export function render(frames, {sampleRate = 44100, seed = 1, eq = null} = {}) {
    const blocks = [];
    const renderer = createRenderer({sampleRate, seed, 'blockSize': 4096, eq, 'onBlock': (block) => blocks.push(block.slice())});
    renderer.push(frames);
    renderer.end();
    return concatBlocks(blocks);
}
