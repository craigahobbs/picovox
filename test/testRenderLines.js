// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {runTool, smallModel, temporaryDirectory, writeModule} from './toolHelpers.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {main} from '../tools/renderLines.js';
import {readFileSync} from 'node:fs';
import {synthesize} from '../lib/index.js';
import test from 'node:test';


// Two paragraphs - a sentence's pause and a paragraph's
const text = 'Call me Ishmael. It is cold.\n\nWait here!';


// Render items with a model module - each item's WAV file's bytes
async function renderItems(directory, modulePath, items) {
    const lines = items.map((item, index) => JSON.stringify({text, 'voice': 'male', 'wav': join(directory, `${index}.wav`), ...item}));
    await main([modulePath], {'stdin': [Buffer.from(`${lines.join('\n')}\n\n`)]});
    return items.map((_item, index) => readFileSync(join(directory, `${index}.wav`)));
}


// A WAV file's samples (16-bit)
function wavSamples(wav) {
    return new Int16Array(wav.buffer.slice(wav.byteOffset + 44, wav.byteOffset + wav.length));
}


test('renderLines', async (context) => {
    // A small model - edits that change nothing are the package's audio exactly (the pauses and the seeds, too), and each
    // edit changes it: the voicing down 60 dB is quieter, the pitch scaled or smoothed is other audio
    const directory = temporaryDirectory(context);
    const modulePath = join(directory, 'voice.js');
    writeModule(modulePath, smallModel());
    const [plain, same, quiet, higher, smooth] = await renderItems(directory, modulePath, [
        {}, {'edits': {'scale': {'f0': 1}, 'add': {'av': 0}, 'smooth': {'f0': 0}}}, {'edits': {'add': {'av': -60, 'ah': -60, 'af': -60}}},
        {'edits': {'scale': {'f0': 1.5}}}, {'edits': {'smooth': {'f0': 100}}}
    ]);
    assert(same.equals(plain));
    const energy = (wav) => wavSamples(wav).reduce((sum, value) => sum + value * value, 0);
    assert(energy(plain) > 0);
    assert(energy(quiet) < 0.01 * energy(plain));
    for (const edited of [higher, smooth]) {
        assert.equal(edited.length, plain.length);
        assert(!edited.equals(plain));
    }

    // An unknown parameter
    await assert.rejects(renderItems(directory, modulePath, [{'edits': {'add': {'pitch': 1}}}]), {'message': 'Unknown parameter pitch'});
});


test('renderLines, hiss', async (context) => {
    // A speaker's hiss depth in place of the model's - for its item alone
    const directory = temporaryDirectory(context);
    const [plain, hissed, after] = await renderItems(directory, 'lib/models/voiceModel.js',
        [{'text': 'More.'}, {'text': 'More.', 'hiss': 30}, {'text': 'More.'}]);
    assert.equal(hissed.length, plain.length);
    assert(!hissed.equals(plain));
    assert(after.equals(plain));
});


test('renderLines, command line', async (context) => {
    // The package's model, as the package speaks
    const wav = join(temporaryDirectory(context), 'out.wav');
    const item = JSON.stringify({'text': 'Hello. Come in.', wav, 'voice': 'female'});
    assert.deepEqual(await runTool('tools/renderLines.js', [], {'input': item}), {'status': 0, 'stdout': '', 'stderr': ''});
    const {samples} = await synthesize('Hello. Come in.', {'voice': 'female', 'seed': 1000});
    const written = wavSamples(readFileSync(wav));
    assert.equal(written.length, samples.length);
    assert(written.every((value, index) => value === Math.round(samples[index] * 32767)));
});
