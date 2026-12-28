// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool, smallModel, temporaryDirectory, writeModule} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {main} from '../tools/unpack.js';
import {readFileSync} from 'node:fs';
import test from 'node:test';


test('unpack', async (context) => {
    // A packaged module's export - its manifest and its weights
    const directory = temporaryDirectory(context);
    const model = smallModel();
    const modulePath = join(directory, 'voice.js');
    const outPath = join(directory, 'export');
    writeModule(modulePath, model);
    const stderr = captureStream();
    assert.equal(await main([modulePath, outPath], {stderr}), 0);
    assert.equal(stderr.text, '');
    assert.deepEqual(JSON.parse(readFileSync(`${outPath}.json`, 'utf8')), model.manifest);
    assert.deepEqual(new Uint8Array(readFileSync(`${outPath}.bin`)), model.weights);
});


test('unpack, usage', async () => {
    const usage = 'usage: node tools/unpack.js MODULE.js OUT\n';
    const stderr = captureStream();
    assert.equal(await main(['voice.js'], {stderr}), 2);
    assert.equal(stderr.text, usage);
    assert.deepEqual(await runTool('tools/unpack.js', []), {'status': 2, 'stdout': '', 'stderr': usage});
});
