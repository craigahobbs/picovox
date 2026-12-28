// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {readFileSync, writeFileSync} from 'node:fs';
import {runTool, smallModel, temporaryDirectory, writeExport, writeModule} from './toolHelpers.js';
import {NAMES} from '../lib/params.js';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {main} from '../tools/speak.js';
import test from 'node:test';


// Run the tool - its report
async function speak(context, args) {
    const log = context.mock.method(console, 'log', () => null);
    await main(args);
    log.mock.restore();
    assert.equal(log.mock.callCount(), 1);
    return JSON.parse(log.mock.calls[0].arguments[0]);
}


// A WAV file's sample rate, sample count, and peak
function wavInfo(path) {
    const wav = readFileSync(path);
    const samples = new Int16Array(wav.buffer.slice(wav.byteOffset + 44, wav.byteOffset + wav.length));
    const loudest = samples.reduce((largest, value) => Math.max(largest, Math.abs(value)), 0);
    return {'rate': wav.readUInt32LE(24), 'count': samples.length, 'peak': loudest};
}


// The rendered audio's peak (0.89) as a 16-bit sample
const peak = Math.round(0.89 * 32767);


test('speak', async (context) => {
    // A text with an export of a model - the audio at its peak, and the frames
    const directory = temporaryDirectory(context);
    const model = join(directory, 'voice');
    writeExport(model, smallModel());
    const wav = join(directory, 'out.wav');
    const params = join(directory, 'out.json');
    const report = await speak(context, ['-m', model, 'Call me Ishmael.', '-o', wav, '--params', params]);
    const {frameRate, names, frames, eq, sentences} = JSON.parse(readFileSync(params, 'utf8'));
    assert.deepEqual([frameRate, names, eq.length, sentences.length], [200, NAMES, 24, 1]);
    assert(frames.length > 1 && frames.every((frame) => frame.length === NAMES.length));
    assert(frames.flat().every((value) => Math.round(value * 10000) / 10000 === value));
    assert.equal(report.count, 1);
    assert.equal(report.audioSeconds, (frames.length - 1) / 200);
    assert(report.networkSeconds > 0 && report.renderSeconds > 0 && report.loadSeconds > 0);
    assert.equal(report.realTimeRender, report.audioSeconds / report.renderSeconds);
    assert.equal(report.realTimeTotal, report.audioSeconds / (report.networkSeconds + report.renderSeconds));
    const info = wavInfo(wav);
    assert.deepEqual([info.rate, info.peak], [44100, peak]);
    assert(Math.abs(info.count / 44100 - report.audioSeconds) < 0.1);

    // The rate (a duration multiplier), the speaker, the sample rate, and the seed
    const base = readFileSync(wav);
    const slow = await speak(context, ['-m', model, 'Call me Ishmael.', '--rate', '2']);
    assert(slow.audioSeconds > 1.5 * report.audioSeconds);
    assert.deepEqual([slow.renderSeconds, slow.realTimeRender], [0, null]);
    for (const [name, value] of [['--speaker', '1'], ['-s', '2']]) {
        await speak(context, ['-m', model, 'Call me Ishmael.', '-o', wav, name, value]);
        assert(!readFileSync(wav).equals(base), name);
    }
    await speak(context, ['-m', model, 'Call me Ishmael.', '-o', wav, '-r', '16000']);
    assert.equal(wavInfo(wav).rate, 16000);
    await speak(context, ['-m', model, 'Call me Ishmael.', '-o', wav, '-s', '1', '--speaker', '0', '--rate', '1']);
    assert(readFileSync(wav).equals(base));

    // No words - silence
    assert.equal((await speak(context, ['-m', model, '...', '-o', wav])).audioSeconds, 0);
    assert.equal(wavInfo(wav).peak, 0);
});


test('speak, batch', async (context) => {
    // Each item with its own seed, speaker, and rate - else the command line's
    const directory = temporaryDirectory(context);
    const model = join(directory, 'voice.js');
    writeModule(model, smallModel());
    const paths = ['a', 'b', 'c', 'd'].map((name) => join(directory, `${name}.wav`));
    const text = 'It is cold.';
    const batch = join(directory, 'batch.json');
    writeFileSync(batch, JSON.stringify([
        {text, 'wav': paths[0]}, {text, 'wav': paths[1], 'seed': 7, 'speaker': 1, 'rate': 1.5}, {text, 'wav': paths[2], 'seed': 8}
    ]));
    const report = await speak(context, ['-m', model, '--batch', batch, '-s', '7', '--speaker', '1', '--rate', '1.5']);
    assert.equal(report.count, 3);
    const [first, second, third] = paths.slice(0, 3).map((path) => readFileSync(path));
    assert(first.equals(second));
    assert.equal(third.length, first.length);
    assert(!third.equals(first));
    await speak(context, ['-m', model, text, '-o', paths[3], '-s', '7', '--speaker', '1', '--rate', '1.5']);
    assert(readFileSync(paths[3]).equals(first));
});


test('speak, command line', async (context) => {
    const wav = join(temporaryDirectory(context), 'out.wav');
    const {status, stdout, stderr} = await runTool('tools/speak.js', ['-m', 'lib/models/voiceModel.js', 'Hello.', '-o', wav]);
    assert.deepEqual([status, stderr, JSON.parse(stdout).count], [0, '', 1]);
    assert.equal(wavInfo(wav).peak, peak);

    // No model
    const usage = await runTool('tools/speak.js', ['Hello.', '-o', wav]);
    assert.equal(usage.status, 1);
    assert.match(usage.stderr, /Error: usage: node tools\/speak\.js -m MODEL/);
});
