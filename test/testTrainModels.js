// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {repository, temporaryDirectory} from './toolHelpers.js';
import {strict as assert} from 'node:assert';
import {execFileSync} from 'node:child_process';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


test('trainmodels', (context) => {
    // With the hook, the generated models' imports are TRAIN_MODELS's - relative or absolute - and other imports are theirs
    const directory = temporaryDirectory(context);
    writeFileSync(join(directory, 'g2pModel.js'), 'export const g2pModel = "trained g2p";\n');
    writeFileSync(join(directory, 'voiceModel.js'), 'export const weights = "trained voice";\n');
    writeFileSync(join(directory, 'package.json'), '{"type": "module"}\n');
    const lib = (path) => JSON.stringify(pathToFileURL(join(repository, 'lib', path)).href);
    const script = join(directory, 'script.js');
    writeFileSync(script, [
        `import {g2pModel} from ${lib('models/g2pModel.js')};`,
        `import {weights} from ${lib('synthesis/../models/voiceModel.js')};`,
        `import {defaultVoice} from ${lib('synthesis.js')};`,
        'console.log(JSON.stringify([g2pModel, weights, defaultVoice]));',
        ''
    ].join('\n'));
    const env = {
        ...process.env, 'NODE_OPTIONS': `--import=${JSON.stringify(join(repository, 'tools/trainmodels.js'))}`, 'TRAIN_MODELS': directory
    };
    const output = execFileSync(process.execPath, [script], {env, 'encoding': 'utf8'});
    assert.deepEqual(JSON.parse(output), ['trained g2p', 'trained voice', 'male']);
});
