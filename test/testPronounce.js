// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, repository, runTool} from './toolHelpers.js';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {main} from '../tools/pronounce.js';
import test from 'node:test';


// Texts and their lines - the words as they're said (a dash's comma, a Roman numeral, a number, a word in capitals), a
// heteronym marked
const titleLines = 'Chapter IV.\n    chapter[CH AE1 P T ER0] four[F AO1 R] <period>\n';
const readLines = 'He read it — twice. NASA paid $5!\n' +
    '    he[HH IY0] read*[R EH1 D] it[IH0 T] <comma>\n' +
    '    twice[T W AY1 S] <period>\n' +
    '    nasa[N AE1 S AH0] paid[P EY1 D] five[F AY1 V] dollars[D AA1 L ER0 Z] <exclamation>\n';


test('pronounce', async () => {
    // The arguments' texts
    const stdout = captureStream();
    await main(['Chapter IV.', 'He read it — twice. NASA paid $5!'], {stdout});
    assert.equal(stdout.text, titleLines + readLines);
});


test('pronounce, standard input', async () => {
    // Standard input's lines (a character split between its chunks, blank lines skipped), with a G2P module
    const input = Buffer.from('Chapter IV.\n\n  \nHe read it — twice. NASA paid $5!\n');
    const split = input.indexOf('—') + 1;
    const stdout = captureStream();
    await main(['-m', join(repository, 'lib/models/g2pModel.js')], {'stdin': [input.subarray(0, split), input.subarray(split)], stdout});
    assert.equal(stdout.text, titleLines + readLines);
});


test('pronounce, command line', async () => {
    assert.deepEqual(await runTool('tools/pronounce.js', ['Chapter IV.']), {'status': 0, 'stdout': titleLines, 'stderr': ''});
});
