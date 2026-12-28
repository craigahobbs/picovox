// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {defaultTexts, runBench, runTiming} from '../tools/perf/timing.js';
import {repository, temporaryDirectory, writeLib} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import test from 'node:test';


test('timing.runTiming', async () => {
    // The package's lib/ - each pass, voice, and text, its stages and its stream
    const lib = pathToFileURL(join(repository, 'lib')).href;
    const result = await runTiming({lib, 'texts': ['Hello.', 'Yes.'], 'voices': ['male', 'female'], 'sampleRate': 16000});
    assert.deepEqual([result.lib, result.passes, result.sampleRate], [lib, 2, 16000]);
    assert.deepEqual(Object.keys(result.load), ['codeMs', 'g2pImportMs', 'g2pUnpackMs', 'voiceImportMs', 'voiceUnpackMs']);
    assert(Object.values(result.load).every((value) => Number.isInteger(value) && value >= 0));
    assert.deepEqual(result.runs.map(({pass, voice, text}) => [pass, voice, text]), [
        [0, 'male', 0], [0, 'male', 1], [0, 'female', 0], [0, 'female', 1],
        [1, 'male', 0], [1, 'male', 1], [1, 'female', 0], [1, 'female', 1]
    ]);
    for (const [index, {stages, stream}] of result.runs.entries()) {
        // The stream is the stages' audio and a sentence's pause (0.4 s), its first speech within its time
        assert(stages.audio > 0.2 && stages.networkSpeed > 0 && stages.renderSpeed > 0);
        assert(Math.abs(stream.audio - stages.audio - 0.4) < 0.1);
        assert(stream.firstMs <= stream.streamMs && stream.streamSpeed > 0 && !('firstSpeed' in stream));

        // The same output in each pass
        assert.match(stages.checksum, /^[0-9a-f]{8}$/);
        assert.equal(stages.checksum, result.runs[index % 4].stages.checksum);
        assert.equal(stream.checksum, result.runs[index % 4].stream.checksum);
    }
    assert.equal(new Set(result.runs.map(({stages}) => stages.checksum)).size, 4);
});


test('timing.runTiming, options', async (context) => {
    // A stand-in lib with profiles, over the default texts - a frame a word, each a sample of 0.5 times the voice's gain
    const directory = temporaryDirectory(context);
    writeLib(join(directory, 'lib'), {
        'render': 'export const render = (frames) => Float32Array.from(frames, ([level, gain]) => level * gain);\n' +
            'export const createRenderer = ({onBlock}) => ({"push": (frames) => onBlock(render(frames)), "end": () => null});\n' +
            'export const renderProfile = (reset) => ({"render": reset});\n',
        'model': 'export const streamFrames = (model, text, {speaker}) => ({\n' +
            '    "chunks": text.split(" ").map(() => [[0.5, speaker + 1]]), "eq": null\n});\n' +
            'export const modelProfile = (reset) => ({"model": reset});\n'
    });
    const lib = pathToFileURL(join(directory, 'lib')).href;
    const result = await runTiming({lib, 'passes': 1, 'stream': false});
    assert.deepEqual(result.runs.map(({stages, ...run}) => [run, stages.audio]), defaultTexts.map((text, index) => [
        {'pass': 0, 'voice': 'male', 'text': index, 'profile': {'render': true}, 'modelProfile': {'model': true}},
        Math.round(100 * text.split(' ').length / 200) / 100
    ]));

    // The checksum - FNV-1a of the samples' bytes: one sample, 0.5 (00 00 00 3f)
    const {'runs': [{stages, stream}]} = await runTiming({lib, 'texts': ['one'], 'passes': 1});
    let hash = 0x811c9dc5n;
    for (const byte of [0n, 0n, 0n, 0x3fn]) {
        hash = ((hash ^ byte) * 0x01000193n) & 0xffffffffn;
    }
    assert.equal(stages.checksum, hash.toString(16).padStart(8, '0'));
    assert.equal(stream.audio, Math.round(100 * 3 / 24000) / 100);

    // The stream alone
    const {'runs': [run]} = await runTiming({lib, 'texts': ['one'], 'passes': 1, 'stages': false});
    assert.deepEqual([run.stages, run.stream.checksum], [undefined, stream.checksum]);
});


test('timing.runBench', (context) => {
    // Each workload's times, a repetition each - the WebAssembly dot product is JavaScript's
    const {checksum, wasmChecksum, ...times} = runBench({'repeats': 2});
    assert.deepEqual(Object.keys(times), ['speedCheck', 'trig', 'dot', 'wasm']);
    for (const [name, values] of Object.entries(times)) {
        assert.equal(values.length, 2, name);
        assert(values.every((value) => value >= 0), name);
    }
    let dot = 0;
    for (let index = 0; index < 1 << 16; index++) {
        dot += Math.sin(index) * Math.cos(index);
    }
    assert.equal(wasmChecksum, Math.round(30 * dot) % 1000);
    assert(Number.isInteger(checksum));

    // Without WebAssembly (Lockdown Mode)
    context.mock.property(globalThis, 'WebAssembly', undefined);
    const {wasm, dot: dotTimes} = runBench({'repeats': 1});
    assert.match(wasm, /^unavailable: /);
    assert.equal(dotTimes.length, 1);
});
