// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {readFileSync, writeFileSync} from 'node:fs';
import {runTool, temporaryDirectory, writeLib} from './toolHelpers.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {deflateRawSync} from 'node:zlib';
import {join} from 'node:path';
import {main} from '../tools/perf/speed.js';
import process from 'node:process';
import test from 'node:test';


// A timing of two passes and two texts - the first pass's front end 10.4 ms, the last pass's audio 3 s, its network 20 ms,
// and its render 40 ms
const timing = {
    'passes': 2, 'runs': [
        {'pass': 0, 'stages': {'frontMs': 7, 'audio': 1, 'networkMs': 90, 'renderMs': 90}},
        {'pass': 0, 'stages': {'frontMs': 3.4, 'audio': 2, 'networkMs': 90, 'renderMs': 90}},
        {'pass': 1, 'stages': {'frontMs': 1, 'audio': 1, 'networkMs': 5, 'renderMs': 15}},
        {'pass': 1, 'stages': {'frontMs': 1, 'audio': 2, 'networkMs': 15, 'renderMs': 25}}
    ]
};
const speed = 'new words 10 ms  network 150.00x  render 75.00x  both 50.00x real time';


// Time libs in a working directory with stand-in engines - {lines (printed), runs (each engine's command, and its lib's G2P)}
async function timeLibs(context, cwd, args) {
    const runs = [];
    const log = context.mock.method(console, 'log', () => null);
    const cwdMock = context.mock.method(process, 'cwd', () => cwd);
    await main(args, (engine, engineArgs) => {
        const entry = readFileSync(engineArgs.at(-1), 'utf8');
        const options = JSON.parse(entry.match(/runTiming\((.*?)\)\)\)/)[1]);
        const g2pModule = readFileSync(join(options.lib, 'models/g2pModel.js'), 'utf8');
        runs.push({engine, engineArgs, options, 'g2p': JSON.parse(g2pModule.match(/^export const g2pModel = (.*);/)[1])});
        return `a warning\n${JSON.stringify(timing)}\n`;
    });
    cwdMock.mock.restore();
    log.mock.restore();
    return {'lines': log.mock.calls.map((call) => call.arguments[0]), runs};
}


test('speed', async (context) => {
    // Two libs, each in a process of Node's interpreter
    const cwd = temporaryDirectory(context);
    const entry = join(cwd, 'build/perf/speed/entry.mjs');
    const lib = join(cwd, 'lib');
    writeLib(lib);
    const {lines, runs} = await timeLibs(context, cwd, [lib, lib, '--voices', 'male,female']);
    assert.deepEqual(lines, [`${lib.padEnd(12)} ${speed}`, `${lib.padEnd(12)} ${speed}`]);
    assert.equal(runs.length, 2);
    assert.deepEqual([runs[0].engine, runs[0].engineArgs], [process.execPath, ['--jitless', entry]]);
    assert.deepEqual(runs[0].options, {lib, 'voices': ['male', 'female'], 'passes': 2, 'stream': false});

    // With a JIT
    assert.deepEqual((await timeLibs(context, cwd, [lib, '--jit'])).runs[0].engineArgs, [entry]);
});


test('speed, jsc', async (context) => {
    // JavaScriptCore's shell times a copy of the lib with the G2P's weights inflated - a section that's deflated, or not
    const cwd = temporaryDirectory(context);
    const entry = join(cwd, 'build/perf/speed/entry.mjs');
    const lib = join(cwd, 'lib');
    const weights = Buffer.from('the weights').toString('base64');
    const deflated = {'deflate': true, 'weights': deflateRawSync('the weights').toString('base64')};
    const inflated = {'deflate': false, weights};
    const models = {'models/g2pModel': `export const g2pModel = ${JSON.stringify({'letters': 'ab', ...deflated, 'context': inflated})};\n`};
    writeLib(lib, models);
    const jsc = '/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc';
    context.mock.property(process, 'env', {...process.env, 'JSC': undefined});
    const {'runs': [run]} = await timeLibs(context, cwd, [lib, '--jsc']);
    assert.deepEqual([run.engine, run.engineArgs], [jsc, ['--useJIT=false', '-m', entry]]);
    assert.equal(run.options.lib, join(cwd, 'build/perf/speed/lib'));
    assert.deepEqual(run.g2p, {'letters': 'ab', ...inflated, 'context': inflated});

    // The JSC environment variable's, with its JIT
    process.env.JSC = '/other/jsc';
    const {'runs': [other]} = await timeLibs(context, cwd, [lib, '--jsc', '--jit']);
    assert.deepEqual([other.engine, other.engineArgs], ['/other/jsc', ['-m', entry]]);
});


test('speed, command line', async (context) => {
    // A variant's name - timed in Node, then in a stand-in for JavaScriptCore's shell (Node, its options dropped)
    const cwd = temporaryDirectory(context);
    writeLib(join(cwd, 'build/perf/variants/fast/lib'));
    const jsc = join(cwd, 'jsc');
    writeFileSync(jsc, `#!/bin/sh\nexec '${process.execPath}' "$3"\n`, {'mode': 0o755});
    for (const args of [['fast'], ['fast', '--jsc']]) {
        const {status, stdout, stderr} = await runTool('tools/perf/speed.js', args, {cwd, 'env': {'JSC': jsc}});
        assert.deepEqual([status, stderr], [0, '']);
        assert.match(stdout, /^fast {9}new words \d+ ms {2}network \S+x {2}render \S+x {2}both \S+x real time\n$/);
    }
});
