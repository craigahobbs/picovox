// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {repository, runTool, temporaryDirectory, writeLib} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {main} from '../tools/perf/compare.js';
import test from 'node:test';


// Compare libs over short texts - the lines printed
async function compare(context, args) {
    const log = context.mock.method(console, 'log', () => null);
    await main(args, ['one two three four', 'one']);
    log.mock.restore();
    return log.mock.calls.map((call) => call.arguments[0]);
}


test('compare', async (context) => {
    // Stand-in libs - the reference's frames are {level 0.5, gain 1 (male) or 2 (female)}, each a sample of 0.5 or 1
    const directory = temporaryDirectory(context);
    const lib = (name) => join(directory, name);
    const model = (frames) => ({
        'model': `export const streamFrames = (model, text, {speaker}) => ({"chunks": [${frames}], "eq": null});\n`
    });
    writeLib(lib('reference'));
    writeLib(lib('same'));
    writeLib(lib('render'), {
        'render': 'export const render = (frames) => Float32Array.from(frames, ([level, gain]) => 0.9 * level * gain);\n'
    });
    writeLib(lib('model'), model('text.split(" ").map(() => [0.5, 1.1 * (speaker + 1)])'));
    writeLib(lib('short'), model('[[0.5, speaker + 1]]'));

    // The same output
    assert.deepEqual(await compare(context, [lib('same'), '--ref', lib('reference')]), ['male/0', 'male/1', 'female/0', 'female/1'].map(
        (name) => `${name}: network identical; render identical; pipeline identical`
    ));

    // The renderer's samples a tenth quieter - 20 dB below the signal, 0.05 the largest difference
    assert.deepEqual(await compare(context, [lib('render'), '--ref', lib('reference'), '--voices', 'male']), ['male/0', 'male/1'].map(
        (name) => `${name}: network identical; render SNR 20.0 dB (largest 5.0e-2); pipeline SNR 20.0 dB (largest 5.0e-2)`
    ));

    // The network's gain a tenth higher, of its range (0 to 1) - the female voice's is 2
    assert.deepEqual(await compare(context, ['--voices', 'female', '--ref', lib('reference'), lib('model')]), ['female/0', 'female/1'].map(
        (name) => `${name}: network largest 2.0e-1 of a range; render identical; pipeline SNR 20.0 dB (largest 1.0e-1)`
    ));

    // Fewer frames
    assert.deepEqual(await compare(context, [lib('short'), '--ref', lib('reference'), '--voices', 'male']), [
        'male/0: network 1 frames vs 4; render identical; pipeline length 1 vs 4',
        'male/1: network identical; render identical; pipeline identical'
    ]);
});


test('compare, lib', async (context) => {
    // The package's lib/ against itself
    assert.deepEqual(await compare(context, [join(repository, 'lib'), '--ref', join(repository, 'lib'), '--voices', 'male']), [
        'male/0: network identical; render identical; pipeline identical', 'male/1: network identical; render identical; pipeline identical'
    ]);
});


test('compare, command line', async (context) => {
    // A variant's name, against the working directory's lib/
    const cwd = temporaryDirectory(context);
    writeLib(join(cwd, 'lib'));
    writeLib(join(cwd, 'build/perf/variants/fast/lib'));
    assert.deepEqual(await runTool('tools/perf/compare.js', ['fast', '--voices', 'male'], {cwd}), {
        'status': 0, 'stderr': '',
        'stdout': 'male/0: network identical; render identical; pipeline identical\n' +
            'male/1: network identical; render identical; pipeline identical\n'
    });
});
