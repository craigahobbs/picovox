// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {smallModel, temporaryDirectory, writeExport, writeModule} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {loadModel} from '../lib/model.js';
import {loadVoice} from '../tools/loadVoice.js';
import test from 'node:test';


test('loadVoice', async (context) => {
    // A packaged module and an export of a model load as the model
    const directory = temporaryDirectory(context);
    const model = smallModel();
    const {tensors} = loadModel(model.manifest, model.weights.buffer);
    writeModule(join(directory, 'voice.js'), model);
    writeExport(join(directory, 'voice'), model);
    for (const name of ['voice.js', 'voice']) {
        const voice = await loadVoice(join(directory, name));
        assert.deepEqual(voice.manifest, model.manifest, name);
        assert.deepEqual(voice.tensors, tensors, name);
    }
});
