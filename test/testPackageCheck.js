// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {appendFileSync, writeFileSync} from 'node:fs';
import {loadModel, speakFrames} from '../lib/model.js';
import {runTool, smallModel, temporaryDirectory, writeExport, writeModule} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {g2pModel} from '../lib/models/g2pModel.js';
import {join} from 'node:path';
import {loadG2p} from '../lib/g2p.js';
import {setPronouncer} from '../lib/lexicon.js';
import test from 'node:test';


// Check a packaged model against an export (the small model's, or another)
async function check(context, packaged, extraSource = '', exported = smallModel()) {
    const directory = temporaryDirectory(context);
    const modulePath = join(directory, 'voice.js');
    writeModule(modulePath, packaged);
    appendFileSync(modulePath, extraSource);
    writeFileSync(join(directory, 'package.json'), '{"type": "module"}\n');
    writeExport(join(directory, 'voice'), exported);
    return {modulePath, ...await runTool('tools/packagecheck.js', [modulePath, join(directory, 'voice')])};
}


// Check that a package fails, with an error
async function checkFails(context, packaged, error, extraSource, exported) {
    const {status, stdout, stderr} = await check(context, packaged, extraSource, exported);
    assert.deepEqual([status, stdout], [1, ''], stderr);
    assert.match(stderr, error);
}


test('packagecheck', async (context) => {
    // The same model - its provenance aside
    const {manifest, weights} = smallModel();
    const packaged = {'manifest': {...manifest, 'provenance': {'commit': 'abc'}}, weights};
    const {modulePath, status, stdout, stderr} = await check(context, packaged);
    assert.deepEqual([status, stderr], [0, '']);
    const {frames, importSeconds, loadSeconds, ...report} = JSON.parse(stdout);
    assert.deepEqual(report,
        {'package': modulePath, 'encoding': 'raw', 'tensors': manifest.tensors.length, 'identical': true, 'worker': true});
    assert(importSeconds > 0 && loadSeconds > 0);

    // The frames compared - its two texts'
    setPronouncer(await loadG2p(g2pModel));
    const model = loadModel(manifest, weights.buffer);
    const texts = ['Call me Ishmael.', '"Where are you going?" she asked, and he said nothing at all.'];
    assert.equal(frames, texts.reduce((sum, text) => sum + speakFrames(model, text).frames.length, 0));
});


test('packagecheck, tensors', async (context) => {
    // A weight's bit changed
    const {manifest, weights} = smallModel();
    const changed = Uint8Array.from(weights);
    changed[0] ^= 1;
    await checkFails(context, {manifest, 'weights': changed}, /Error: tensor \S+ differs/);

    // A tensor missing
    const [{name}] = manifest.tensors;
    await checkFails(context, {'manifest': {...manifest, 'tensors': manifest.tensors.slice(1)}, weights},
        new RegExp(`Error: tensor ${name} differs`));
});


test('packagecheck, manifest', async (context) => {
    // Another manifest, or a tensor the export doesn't have
    const {manifest, weights} = smallModel();
    const error = /Error: the package's tensors or manifest differ/;
    await checkFails(context, {'manifest': {...manifest, 'defaultSpeaker': 1}, weights}, error);
    const tensors = [...manifest.tensors, {...manifest.tensors[0], 'name': 'extra'}];
    await checkFails(context, {'manifest': {...manifest, tensors}, weights}, error);
});


test('packagecheck, frames', async (context) => {
    // A manifest that differs only as JSON doesn't tell - a speaker's hiss depth that isn't a number, null in JSON
    const {manifest, weights} = smallModel();
    const [speaker, ...others] = manifest.speakers;
    const speakers = [{...speaker, 'hiss': null}, ...others];
    const model = {'manifest': {...manifest, 'sonorants': ['AA1', 'M', 'L'], speakers}, weights};
    await checkFails(context, model, /Error: frames differ: Call me Ishmael\./, 'manifest.speakers[0].hiss = NaN;\n', model);
});


test('packagecheck, browser', async (context) => {
    // A module that imports a Node built-in, or a package
    await checkFails(context, smallModel(), /Error: file:.*voice\.js imports node:fs/, 'import "node:fs";\n');
    await checkFails(context, smallModel(), /Error: file:.*voice\.js imports jsdoc/, 'import "jsdoc";\n');
});


test('packagecheck, worker', async (context) => {
    // A module that's another model where Node's built-ins are found (in the worker, they're not hidden), and one that fails
    const {manifest, weights} = smallModel();
    const changed = 'if (globalThis.process.getBuiltinModule) {\n    manifest.tensors[0].offset += 4;\n}\n';
    await checkFails(context, {manifest, weights}, /Error: the worker's model differs/, changed);
    await checkFails(context, {manifest, weights}, /Error: only in a browser/,
        'if (globalThis.process.getBuiltinModule) {\n    throw new Error("only in a browser");\n}\n');
});
