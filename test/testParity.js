// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {dirname, join} from 'node:path';
import {repository, runTool, temporaryDirectory} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {main} from '../tools/parity.js';
import {readFileSync} from 'node:fs';
import test from 'node:test';


test('parity', async (context) => {
    const inputs = JSON.parse(readFileSync(join(repository, 'test/parity-inputs.json'), 'utf8'));
    const outPath = join(temporaryDirectory(context), 'out/parity.json');
    await main([outPath]);
    const outputs = JSON.parse(readFileSync(outPath, 'utf8'));

    // Every input's output
    assert.deepEqual(Object.keys(outputs),
        ['tokenize', 'pronounce', 'spelled', 'expTanh', 'rng', 'lfHarmonics', 'render', 'export']);
    assert.equal(outputs.tokenize.length, inputs.tokenize.texts.length);
    const {words} = inputs.pronounce;
    assert.deepEqual(outputs.pronounce[words.indexOf('hello')].map((phone) => phone.replace(/\d/, '')), ['HH', 'AH', 'L', 'OW']);
    assert.equal(outputs.spelled.length, words.length);
    assert.deepEqual([outputs.rng.uniform.length, outputs.rng.gauss.length], [inputs.rng.uniform.length, inputs.rng.gauss.length]);
    assert(outputs.rng.uniform.every((value) => value >= 0 && value < 1));

    // Math.exp and Math.tanh of doubles as bits - of 0 and -0, exact
    assert.deepEqual(inputs.expTanh.values.slice(0, 2), ['0000000000000000', '8000000000000000']);
    assert.deepEqual(outputs.expTanh.exp.slice(0, 2), ['3ff0000000000000', '3ff0000000000000']);
    assert.deepEqual(outputs.expTanh.tanh.slice(0, 2), ['0000000000000000', '8000000000000000']);
    assert.equal(outputs.expTanh.tanh.length, inputs.expTanh.values.length);

    // The harmonics of each row, and the frames' samples - the equalizer changes them
    for (const part of ['real', 'imag']) {
        assert.deepEqual(outputs.lfHarmonics[part].map((row) => row.length), inputs.lfHarmonics.rows.map(() => inputs.lfHarmonics.count));
    }
    assert.equal(outputs.render.samples.length, outputs.render.samplesEq.length);
    assert(outputs.render.samples.some((sample) => sample !== 0));
    assert.notDeepEqual(outputs.render.samples, outputs.render.samplesEq);

    // The exported model's texts - a frame's parameters, and as many frames as the durations sum to (each a decoder step of
    // its subframes), and the end frame
    const {subframes} = inputs.export.manifest.config;
    assert.equal(outputs.export.length, inputs.export.texts.length);
    for (const {durations, frames, eq} of outputs.export) {
        assert.equal(frames.length, subframes * durations.reduce((sum, duration) => sum + duration, 0) + 1);
        assert(frames.every((frame) => frame.length === inputs.export.manifest.parameterNames.length));
        assert.equal(eq.length, inputs.export.manifest.eq.length);
    }

    // The command line - the default path, the same outputs
    const cwd = dirname(outPath);
    assert.deepEqual(await runTool('tools/parity.js', [], {cwd}), {'status': 0, 'stdout': '', 'stderr': ''});
    assert(readFileSync(join(cwd, 'build/parity-outputs.json')).equals(readFileSync(outPath)));
});
