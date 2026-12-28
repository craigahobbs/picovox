// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, repository, runTool, smallModel, temporaryDirectory, writeModule} from './toolHelpers.js';
import {join, relative} from 'node:path';
import {readFileSync, readdirSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {main} from '../tools/trainsamples.js';
import test from 'node:test';


// The recipe's speakers and texts
const {speakers, texts} = JSON.parse(readFileSync(join(repository, 'train/data/train.json'), 'utf8')).samples;


test('trainsamples, command line', async (context) => {
    // A small model with the recipe's speakers (its two speakers' rows, in turn) and its training step
    const directory = temporaryDirectory(context);
    const {manifest, weights} = smallModel();
    const rows = speakers.map(({key, sex}, index) => ({...manifest.speakers[index % 2], key, sex}));
    const modulePath = join(directory, 'voiceModel.js');
    writeModule(modulePath, {'manifest': {...manifest, 'training': {'step': 500}, 'speakers': rows}, weights});
    const out = join(directory, 'samples');
    const count = speakers.length * texts.length;
    const modelName = relative(repository, modulePath);
    assert.deepEqual(await runTool('tools/trainsamples.js', ['--stage', 'voice-b', '--model', modulePath, '--out', out]), {
        'status': 0, 'stderr': '',
        'stdout': `trainsamples: voice-b: ${modelName} (step 500)\n` +
            `trainsamples: voice-b: ${count} samples rendered - ${join(out, 'index.json')}\n`
    });

    // Each speaker's texts - in the index, and each file its seconds long (24 kHz, 16-bit); the work directory gone
    const index = JSON.parse(readFileSync(join(out, 'index.json'), 'utf8'));
    assert.deepEqual(index, speakers.flatMap((speaker) => texts.map((text) => ({
        'stage': 'voice-b', 'model': modelName, 'step': 500, 'label': speaker.label, 'sex': speaker.sex, 'speaker': speaker.key,
        'text': text.key, 'file': `voice-b-${speaker.key}-${text.key}.wav`,
        'seconds': index.find((sample) => sample.speaker === speaker.key && sample.text === text.key).seconds
    }))));
    assert.deepEqual(readdirSync(out).sort(), ['index.json', ...index.map(({file}) => file)].sort());
    for (const {file, seconds} of index) {
        const wav = readFileSync(join(out, file));
        assert(seconds > 0.5, file);
        assert.equal(Math.round(100 * wav.readUInt32LE(40) / 48000) / 100, seconds);
    }
});


test('trainsamples, missing speaker', async (context) => {
    // A model without one of the recipe's speakers fails, and there's no index (this one records no step)
    const out = temporaryDirectory(context);
    const modulePath = join(out, 'voiceModel.js');
    const {manifest, weights} = smallModel();
    writeModule(modulePath, {'manifest': {...manifest, 'training': undefined}, weights});
    const missing = speakers.find(({key}) => !manifest.speakers.some((speaker) => speaker.key === key)).key;
    const stdout = captureStream();
    await assert.rejects(main(['--stage', 'reference', '--model', modulePath, '--out', out], {stdout}),
        {'message': `the speaker ${missing} isn't in the model`});
    assert.equal(stdout.text, `trainsamples: reference: ${relative(repository, modulePath)}\n`);
    assert(!readdirSync(out).includes('index.json'));
});
