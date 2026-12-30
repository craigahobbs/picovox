// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool} from './toolHelpers.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {main} from '../tools/pronounceTokens.js';
import test from 'node:test';


test('pronounceTokens', async () => {
    // Each sentence's words as they're said - a number's words, a heteronym (and its possessive) marked, and the context:
    // seven words each side, within the sentence
    const stdout = captureStream();
    const stdin = [Buffer.from('He read it twice.\n\nThe lead\'s cat sat on the mat for 20 '), Buffer.from('cold nights in May.')];
    await main(['lib/models/g2pModel.js'], {stdin, stdout});
    const tokens = JSON.parse(stdout.text);
    assert.deepEqual(tokens.slice(0, 4), [
        {'word': 'he', 'phones': 'HH IY0', 'ambiguous': false, 'context': '[he] read it twice'},
        {'word': 'read', 'phones': 'R EH1 D', 'ambiguous': true, 'context': 'he [read] it twice'},
        {'word': 'it', 'phones': 'IH0 T', 'ambiguous': false, 'context': 'he read [it] twice'},
        {'word': 'twice', 'phones': 'T W AY1 S', 'ambiguous': false, 'context': 'he read it [twice]'}
    ]);
    assert.deepEqual(tokens.slice(4).map((token) => token.word),
        ['the', 'lead\'s', 'cat', 'sat', 'on', 'the', 'mat', 'for', 'twenty', 'cold', 'nights', 'in', 'may']);
    assert.deepEqual(tokens.filter((token) => token.ambiguous).map((token) => token.word), ['read', 'lead\'s']);
    assert.equal(tokens[5].context, 'the [lead\'s] cat sat on the mat for twenty');
    assert.equal(tokens[12].context, 'lead\'s cat sat on the mat for [twenty] cold nights in may');

    // No text, no words
    const empty = captureStream();
    await main(['lib/models/g2pModel.js'], {'stdin': [], 'stdout': empty});
    assert.equal(empty.text, '[]\n');
});


test('pronounceTokens, command line', async () => {
    assert.deepEqual(await runTool('tools/pronounceTokens.js', ['lib/models/g2pModel.js'], {'input': 'Hello.'}), {
        'status': 0,
        'stdout': '[{"word":"hello","phones":"HH AH0 L OW1","ambiguous":false,"context":"[hello]"}]\n',
        'stderr': ''
    });
});
