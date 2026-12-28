// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool} from './toolHelpers.js';
import {main, silentGaps} from '../tools/pauses.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';
import {voiceTable} from '../lib/synthesis.js';


// Milliseconds of audio at a level (24 kHz)
function level(milliseconds, value) {
    return new Float32Array(24 * milliseconds).fill(value);
}


test('pauses.silentGaps', () => {
    // The silence at the start and the end, and a gap shorter than 100 ms, aren't gaps
    assert.deepEqual(silentGaps([level(200, 0), level(100, 0.5), level(95, 0), level(100, 0.5), level(300, 0)]), []);

    // Gaps - in milliseconds, whatever the blocks; 35 dB below the peak is a gap (0.5 to 0.005 - 40 dB), less isn't (0.05)
    assert.deepEqual(silentGaps([level(50, 0.5), level(100, 0), level(50, 0.5), level(150, 0.005), level(110, 0.005), level(50, 0.5)]),
        [100, 260]);
    assert.deepEqual(silentGaps([level(50, 0.5), level(200, 0.05), level(50, 0.5)]), []);
});


// A line's voice, and its longest gaps (0 - none) as shipped and with the model alone
function parseLine(line) {
    const [, voice, shipped, alone] = line.match(/^ {4}(\S+) +shipped (.*?) +the model alone (.*)$/);
    const longest = (gaps) => Math.max(...gaps.split(', ').map(Number));
    return {voice, 'shipped': longest(shipped), 'alone': longest(alone)};
}


test('pauses', async () => {
    // A voice's pause at a comma - as shipped, no longer than the model's own
    const stdout = captureStream();
    await main(['-v', 'male', 'It was cold, dark.'], {stdout});
    const [text, line, ...rest] = stdout.text.split('\n');
    assert.equal(text, 'It was cold, dark.');
    assert.deepEqual(rest, ['']);
    const {voice, shipped, alone} = parseLine(line);
    assert.equal(voice, 'male');
    assert(shipped >= 100 && shipped <= alone && alone < 1000, line);
});


test('pauses, command line', async () => {
    // Every voice, for each text - a word has no comma, so the settings change nothing
    const {status, stdout, stderr} = await runTool('tools/pauses.js', ['No.', 'Yes.']);
    assert.deepEqual([status, stderr], [0, '']);
    const lines = stdout.replace(/\n$/, '').split('\n');
    const half = voiceTable.length + 1;
    assert.equal(lines.length, 2 * half);
    assert.deepEqual([lines[0], lines[half]], ['No.', 'Yes.']);
    for (const voiceLines of [lines.slice(1, half), lines.slice(half + 1)]) {
        const parsed = voiceLines.map(parseLine);
        assert.deepEqual(parsed.map(({voice}) => voice), voiceTable.map(({key}) => key));
        assert(parsed.every(({shipped, alone}) => shipped === alone));
    }
});
