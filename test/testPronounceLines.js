// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool} from './toolHelpers.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {main} from '../tools/pronounceLines.js';
import test from 'node:test';


test('pronounceLines', async () => {
    // A line of phones for each word, in order - the blank lines skipped
    const stdout = captureStream();
    await main(['lib/models/g2pModel.js'], {'stdin': [Buffer.from('hello\n\nxylo'), Buffer.from('phone\n')], stdout});
    assert.equal(stdout.text, 'HH AH0 L OW1\nZ AY1 L AH0 F OW2 N\n');

    // No words, no lines
    const empty = captureStream();
    await main(['lib/models/g2pModel.js'], {'stdin': [], 'stdout': empty});
    assert.equal(empty.text, '');
});


test('pronounceLines, command line', async () => {
    assert.deepEqual(await runTool('tools/pronounceLines.js', ['lib/models/g2pModel.js'], {'input': 'hello\n'}),
        {'status': 0, 'stdout': 'HH AH0 L OW1\n', 'stderr': ''});
});
