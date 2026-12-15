// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import * as voiceModule from '../lib/models/voiceModel.js';
import {NAMES, PARAMETERS} from '../lib/params.js';
import {loadModel, sentences, speakFrames, streamFrames} from '../lib/model.js';
import {strict as assert} from 'node:assert';
import {g2pModel} from '../lib/models/g2pModel.js';
import {loadG2p} from '../lib/g2p.js';
import {loadPackagedModel} from '../lib/package.js';
import {setPronouncer} from '../lib/lexicon.js';
import test from 'node:test';


// The G2P network pronounces, as in the package
setPronouncer(await loadG2p(g2pModel));


// The package's model
const multi = await loadPackagedModel(voiceModule);


// Frames as plain arrays (for comparisons)
function plain(frames) {
    return frames.map((frame) => Array.from(frame));
}


test('loadModel, encodings', () => {
    // A float32 tensor and a packed 3-bit tensor with per-row scales - in one buffer (the packed values 1, -2, 3, -3, 0, 2 -
    // unsigned 4, 1, 6, 0, 3, 5, little-endian bit by bit)
    const buffer = new ArrayBuffer(24);
    new Float32Array(buffer, 0, 3).set([0.5, -1.25, 3]);
    new Uint8Array(buffer, 12, 3).set([140, 177, 2]);
    new Float32Array(buffer, 16, 2).set([0.5, 2]);

    const manifest = {
        'vocab': ['<pad>', '<unk>', '<bos>', '_'],
        'tensors': [
            {'name': 'float', 'shape': [3], 'offset': 0},
            {'name': 'packed', 'shape': [2, 3], 'offset': 12, 'encoding': 'packed', 'bits': 3, 'scaleOffset': 16}
        ],
        'config': {}
    };
    const model = loadModel(manifest, buffer);
    assert.equal(model.manifest, manifest);
    assert.equal(model.config, manifest.config);
    assert.equal(model.remap.size, 0);
    assert.deepEqual(Array.from(model.tensors.float.data), [0.5, -1.25, 3]);
    assert.deepEqual(model.tensors.float.shape, [3]);
    assert.deepEqual(Array.from(model.tensors.packed.data), [0.5, -1, 1.5, -6, 0, 4]);
});


test('loadModel, remap', () => {
    // The manifest's token remap, as vocabulary ids
    const manifest = {'vocab': ['<pad>', '<unk>', '<bos>', '_'], 'remap': {'<unk>': '_'}, 'tensors': [], 'config': {}};
    const model = loadModel(manifest, new ArrayBuffer(0));
    assert.deepEqual([...model.remap], [[1, 3]]);
    assert.deepEqual(model.tensors, {});
});


test('speakFrames, multi', () => {
    const {frames, eq, sentences: parts} = speakFrames(multi, 'Hello, world. How are you?', {'speaker': 0});
    assert(frames.length > 100);
    assert(frames.every((frame) => frame instanceof Float64Array && frame.length === NAMES.length && frame.every(Number.isFinite)));
    assert.equal(eq.length, 24);
    assert.equal(parts.length, 2);
    assert.equal(parts[0].frameStart, 0);
    assert(parts[1].frameStart > 0);
    assert.equal(parts[0].ids[0], 2);
    assert.equal(parts[0].durations.length, parts[0].ids.length);

    // The end frame repeats the last frame; the frames are 5 ms, two per 10 ms duration
    assert.deepEqual(Array.from(frames[frames.length - 1]), Array.from(frames[frames.length - 2]));
    const durationTotal = parts.reduce((sum, part) => sum + part.durations.reduce((total, duration) => total + duration, 0), 0);
    assert.equal(frames.length, 2 * durationTotal + 1);

    // The jitter and shimmer are the model's
    assert(frames.every((frame) => frame[NAMES.indexOf('jitter')] === multi.config.jitter));
    assert(frames.every((frame) => frame[NAMES.indexOf('shimmer')] === multi.config.shimmer));
});


test('speakFrames, speakers', () => {
    const text = 'Call me Ishmael.';
    const male = speakFrames(multi, text, {'speaker': 0});
    const female = speakFrames(multi, text, {'speaker': 1});
    assert.notDeepEqual(plain(female.frames), plain(male.frames));
    assert.notDeepEqual(female.eq, male.eq);

    // The default speaker is the manifest's (ids may be strings)
    assert.equal(multi.manifest.defaultSpeaker, 0);
    assert.deepEqual(plain(speakFrames(multi, text).frames), plain(male.frames));
    assert.deepEqual(plain(speakFrames(multi, text, {'speaker': null}).frames), plain(male.frames));
    assert.deepEqual(plain(speakFrames(multi, text, {'speaker': '1'}).frames), plain(female.frames));

    // Invalid speakers
    for (const speaker of [{'0': 1}, 'x', 1.5, -1, multi.config.speakers]) {
        assert.throws(() => speakFrames(multi, text, {speaker}), {'message': `invalid speaker ${JSON.stringify(speaker)}`});
    }
});


test('speakFrames, rate and pauses', () => {
    const text = 'Call me Ishmael, said he.';
    const normal = speakFrames(multi, text, {'speaker': 0});
    const slow = speakFrames(multi, text, {'speaker': 0, 'rate': 1.5});
    assert(slow.frames.length > 1.3 * normal.frames.length);

    // A zero rate - no frames
    assert.deepEqual(speakFrames(multi, text, {'rate': 0}).frames, []);

    // No words - no frames
    const empty = speakFrames(multi, '');
    assert.deepEqual(empty.frames, []);
    assert.deepEqual(empty.sentences, []);
});


test('speakFrames, maxCommaPause', async () => {
    // A model whose every phone is 1 frame and every boundary pauses 60 frames - a comma's pause capped, the others not
    const model = await loadPackagedModel(voiceModule);
    model.tensors['duration_out.weight'].data.fill(0);
    model.tensors['duration_out.bias'].data.set([Math.log(2), 20, Math.log(61)]);
    const pauses = (options) => {
        const {sentences: [sentence]} = speakFrames(model, 'Call me, Ishmael.', options);
        return sentence.ids.flatMap((id, index) => (id >= 3 && id < 9 ? [[model.manifest.vocab[id], sentence.durations[index]]] : []));
    };
    assert.deepEqual(pauses({}), [['_', 60], ['<comma>', 60], ['<period>', 60]]);
    assert.deepEqual(pauses({'maxCommaPause': 0.3}), [['_', 60], ['<comma>', 30], ['<period>', 60]]);
    assert.deepEqual(pauses({'maxCommaPause': 0.3, 'rate': 0.5}), [['_', 30], ['<comma>', 15], ['<period>', 30]]);
    assert.deepEqual(pauses({'maxCommaPause': 1}), [['_', 60], ['<comma>', 60], ['<period>', 60]]);
});


test('speakFrames, durations round half to even', async () => {
    // A model whose every phone is 1 frame and no pause - at half rate, each 0.5: the running totals 0.5, 1, 1.5, 2, ...
    // round half to even (0, 1, 2, 2, 2, 3, 4, 4, ...)
    const model = await loadPackagedModel(voiceModule);
    model.tensors['duration_out.weight'].data.fill(0);
    model.tensors['duration_out.bias'].data.set([Math.log(2), -20, 0]);
    const {sentences: [sentence]} = speakFrames(model, 'Shapes.', {'rate': 0.5});
    const isPhone = sentence.ids.map((id) => id >= 9);
    let total = 0;
    let previous = 0;
    const expected = isPhone.map((phone) => {
        total += phone ? 0.5 : 0;
        const end = Math.round(total) % 2 === 1 && total % 1 === 0.5 ? Math.round(total) - 1 : Math.round(total);
        const duration = end - previous;
        previous = end;
        return duration;
    });
    assert.deepEqual(sentence.durations, expected);
    assert.deepEqual(sentence.durations.slice(1, 6), [0, 1, 1, 0, 0]);

    // A padding token (by the remap) takes no time
    const padded = await loadPackagedModel(voiceModule);
    padded.tensors['duration_out.weight'].data.fill(0);
    padded.tensors['duration_out.bias'].data.set([Math.log(3), -20, 0]);
    const plainDurations = speakFrames(padded, 'Shapes.').sentences[0].durations;
    assert(plainDurations.slice(1, -1).every((duration) => duration === 2));
    const [, firstPhone] = speakFrames(padded, 'Shapes.').sentences[0].ids;
    padded.remap.set(firstPhone, 0);
    const paddedDurations = speakFrames(padded, 'Shapes.').sentences[0].durations;
    assert.equal(paddedDurations[1], 0);
    assert.deepEqual(paddedDurations.slice(2), plainDurations.slice(2));
});


test('speakFrames, a missing tensor', () => {
    const broken = {...multi, 'tensors': {...multi.tensors}};
    delete broken.tensors['encoder_norm.weight'];
    assert.throws(() => speakFrames(broken, 'Call me Ishmael.'), {'message': 'model tensor encoder_norm.weight not found'});
});


test('streamFrames', () => {
    // The chunks, in order, are speakFrames's frames - the network runs as they're taken
    const text = 'It was the best of times, it was the worst of times. It was the age of wisdom, it was the age of foolishness.';
    const whole = speakFrames(multi, text, {'speaker': 0});
    const stream = streamFrames(multi, text, {'speaker': 0});
    assert.deepEqual(stream.eq, whole.eq);
    assert.deepEqual(stream.sentences, []);
    const chunks = [...stream.chunks];
    assert(chunks.length > 10);
    // (32 decoder steps of two frames a chunk - each sentence's last chunk shorter)
    assert(chunks.every((chunk) => chunk.length <= 64));
    assert(chunks.filter((chunk) => chunk.length === 64).length >= chunks.length - 3);
    assert.equal(chunks[chunks.length - 1].length, 1);
    assert.deepEqual(plain(chunks.flat()), plain(whole.frames));
    assert.deepEqual(stream.sentences, whole.sentences);
});


test('speakFrames, the head\'s frames', () => {
    // The package's head speaks one frame a decoder frame (config.interpolate): the frame after each is halfway to the
    // next (in the parameters' scales - a log parameter's, the geometric mean), and a sentence's last frames are its last
    // decoder frame's
    assert.equal(multi.config.interpolate, true);
    const text = 'It was the best of times, it was the worst of times. It was the age of wisdom.';
    const {frames, sentences: spoken} = speakFrames(multi, text, {'speaker': 0});
    const isLog = PARAMETERS.map(({scale}) => scale === 'log');
    const fixed = new Set([NAMES.indexOf('jitter'), NAMES.indexOf('shimmer')]);
    const close = (value, expected) => Math.abs(value - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
    let start = 0;
    for (const {durations} of spoken) {
        const count = 2 * durations.reduce((sum, duration) => sum + duration, 0);
        assert(count > 100);
        for (let index = 0; index < count; index += 2) {
            const frame = frames[start + index];
            const next = frames[start + Math.min(index + 2, count - 2)];
            const halfway = Array.from(frame, (value, ix) => (isLog[ix] ? Math.sqrt(value * next[ix]) : 0.5 * (value + next[ix])));
            const between = Array.from(frames[start + index + 1]);
            assert(between.every((value, ix) => fixed.has(ix) || close(value, halfway[ix])), `frame ${index + 1}`);
        }
        assert.notDeepEqual(Array.from(frames[start + 1]), Array.from(frames[start]));
        assert.deepEqual(Array.from(frames[start + count - 1]), Array.from(frames[start + count - 2]));
        start += count;
    }
    // (the end frame)
    assert.equal(start + 1, frames.length);
    assert.deepEqual(Array.from(frames[start]), Array.from(frames[start - 1]));

    // The chunks are the same frames, wherever a chunk ends
    assert.deepEqual(plain([...streamFrames(multi, text, {'speaker': 0}).chunks].flat()), plain(frames));

    // A head of two frames a decoder frame (an exported model without config.interpolate - the voices through 2.0.10) -
    // here the package's head twice, its second frame's pitch higher: each decoder frame's first frame is the package's,
    // and its second the same but its pitch
    const {'data': weight, 'shape': [count, width]} = multi.tensors['head.weight'];
    const bias = multi.tensors['head.bias'].data;
    const twice = (data) => data.constructor.from([...data, ...data]);
    const pitch = NAMES.indexOf('f0');
    const biasTwice = twice(bias);
    biasTwice[count + pitch] += 0.5;
    const config = {...multi.config};
    delete config.interpolate;
    const model = {...multi, config, 'tensors': {
        ...multi.tensors,
        'head.weight': {'data': twice(weight), 'shape': [2 * count, width]},
        'head.bias': {'data': biasTwice, 'shape': [2 * count]}
    }};
    const two = speakFrames(model, text, {'speaker': 0});
    assert.equal(two.frames.length, frames.length);
    for (let index = 0; index + 1 < frames.length; index += 2) {
        const first = Array.from(two.frames[index]);
        const second = Array.from(two.frames[index + 1]);
        assert.deepEqual(first, Array.from(frames[index]));
        assert(second[pitch] > first[pitch]);
        assert.deepEqual(second.toSpliced(pitch, 1), first.toSpliced(pitch, 1));
    }
    assert.deepEqual(plain([...streamFrames(model, text, {'speaker': 0}).chunks].flat()), plain(two.frames));
});


test('speakFrames, a speaker\'s hiss depth', () => {
    // A speaker's hiss depth (manifest.speakers' hiss, dB) lowers the frication noise of the sonorant tokens' frames
    // (manifest.sonorants) and nothing else - a decoder frame's by the depth, the frame between halfway to the next's
    const text = 'She sells sea shells. The zoo is far.';
    const sonorants = multi.manifest.vocab.filter((token) => (/\d$/u).test(token) || ['L', 'M', 'N', 'NG', 'R', 'W', 'Y'].includes(token));
    // (the model without its own depths - bare - and with the first speaker's alone)
    const bareSpeakers = multi.manifest.speakers.map((speaker) => ({...speaker, 'hiss': undefined}));
    const bare = {...multi, 'manifest': {...multi.manifest, 'speakers': bareSpeakers}};
    const speakers = bareSpeakers.map((speaker) => (speaker.id === 0 ? {...speaker, 'hiss': 6} : speaker));
    const model = {...multi, 'manifest': {...multi.manifest, sonorants, speakers}};
    const hiss = NAMES.indexOf('af');
    for (const remap of [multi.remap, new Map([[multi.manifest.vocab.indexOf('S'), multi.manifest.vocab.indexOf('IY1')]])]) {
        const {frames, sentences: spoken} = speakFrames({...bare, remap}, text, {'speaker': 0});
        const quiet = speakFrames({...model, remap}, text, {'speaker': 0});
        assert.deepEqual(quiet.sentences, spoken);
        assert.equal(quiet.frames.length, frames.length);
        const lowered = new Set();
        let start = 0;
        for (const {ids, durations} of spoken) {
            const depths = ids.flatMap((id, index) => Array.from({'length': durations[index]},
                () => (sonorants.includes(multi.manifest.vocab[remap.get(id) ?? id]) ? 6 : 0)));
            for (const [index, depth] of depths.entries()) {
                const between = 0.5 * (depth + depths[Math.min(index + 1, depths.length - 1)]);
                for (const [offset, expected] of [[0, depth], [1, between]]) {
                    const frame = Array.from(frames[start + 2 * index + offset]);
                    const quietFrame = Array.from(quiet.frames[start + 2 * index + offset]);
                    assert(Math.abs(frame[hiss] - quietFrame[hiss] - expected) < 1e-9, `frame ${start + 2 * index + offset}`);
                    assert.deepEqual(quietFrame.toSpliced(hiss, 1), frame.toSpliced(hiss, 1));
                    lowered.add(expected);
                }
            }
            start += 2 * depths.length;
        }
        assert.deepEqual([...lowered].sort(), [0, 3, 6]);
        // (the end frame is the last frame again; the chunks are the same frames)
        assert.deepEqual(Array.from(quiet.frames[start]), Array.from(quiet.frames[start - 1]));
        assert.deepEqual(plain([...streamFrames({...model, remap}, text, {'speaker': 0}).chunks].flat()), plain(quiet.frames));
    }

    // A speaker without a depth (and a depth of none) speaks as the network does
    assert.deepEqual(plain(speakFrames(model, text, {'speaker': 1}).frames), plain(speakFrames(bare, text, {'speaker': 1}).frames));
    const none = {...model, 'manifest': {...model.manifest, 'speakers': speakers.map((speaker) => ({...speaker, 'hiss': 0}))}};
    assert.deepEqual(plain(speakFrames(none, text, {'speaker': 0}).frames), plain(speakFrames(bare, text, {'speaker': 0}).frames));
});


test('sentences', () => {
    const vocabulary = ['<pad>', '<unk>', '<bos>', '_', '<comma>', '<period>', '<question>', '<wh>', '<exclamation>', 'AA0'];
    // Each sentence starts with <bos> and ends at a sentence end
    assert.deepEqual(sentences([2, 9, 4, 9, 5, 9, 6, 9, 7, 9, 8], vocabulary), [[2, 9, 4, 9, 5], [2, 9, 6], [2, 9, 7], [2, 9, 8]]);

    // Without a leading <bos>, and a trailing sentence without an end
    assert.deepEqual(sentences([9, 5, 9, 4, 9], vocabulary), [[2, 9, 5], [2, 9, 4, 9]]);
    assert.deepEqual(sentences([2], vocabulary), []);
    assert.deepEqual(sentences([], vocabulary), []);

    // Text ending in a comma - its last sentence has no sentence end
    const parts = speakFrames(multi, 'Hello there,').sentences;
    assert.equal(parts.length, 1);
    assert.equal(multi.manifest.vocab[parts[0].ids[parts[0].ids.length - 1]], '<comma>');
});
