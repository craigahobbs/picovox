// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool, temporaryDirectory} from './toolHelpers.js';
import {
    examLines, isReading, main, minimums, missDifference, regressionSets, resultLine, wordPhones
} from '../tools/heteronyms.js';
import {readFileSync, writeFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {setPronouncer} from '../lib/lexicon.js';
import test from 'node:test';


// The regression sets' sentences
const regressionItems = regressionSets.flatMap((path) => JSON.parse(readFileSync(path, 'utf8')));


test('heteronyms.regressionSets', () => {
    // Every set's sentences - each a word in its text (its accents aside), with its readings, of a kind with a minimum - and
    // every kind is there
    for (const {word, text, kind, accept, reject} of regressionItems) {
        assert(text.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().includes(word), text);
        assert(accept.length > 0 && Array.isArray(reject), text);
        assert(kind in minimums, text);
    }
    assert.deepEqual(new Set(regressionItems.map(({kind}) => kind)), new Set(Object.keys(minimums)));
});


test('heteronyms.isReading', () => {
    // An accepted variant, or one without its stress - but not a rejected variant's phones
    const reading = {'accept': ['L IY1 D'], 'reject': ['L EH1 D']};
    assert.equal(isReading('L IY1 D', reading), true);
    assert.equal(isReading('L IY0 D', reading), true);
    assert.equal(isReading('L EH1 D', reading), false);
    const stress = {'accept': ['K AH0 N T EH1 N T'], 'reject': ['K AH1 N T EH0 N T']};
    assert.equal(isReading('K AH0 N T EH1 N T', stress), true);
    assert.equal(isReading('K AH0 N T EH2 N T', stress), false);
});


test('heteronyms.wordPhones', () => {
    // An occurrence of a word in a text - its phones, the punctuation's none
    let count = 0;
    setPronouncer((word) => (word === 'read' ? ['R', `EH${count++}`, 'D'] : ['AH0']));
    assert.equal(wordPhones('Read what you read.', 'read'), 'R EH0 D');
    count = 0;
    assert.equal(wordPhones('Read what you read.', 'read', 2), 'R EH1 D');
    assert.equal(wordPhones('Read it.', 'read', 2), null);
});


test('heteronyms.resultLine', () => {
    const kinds = {'default': {'right': 9, 'total': 10}, 'names': {'right': 1, 'total': 3}};
    assert.deepEqual(resultLine(kinds, {'default': 0.9, 'names': 0.3}), {
        'line': 'heteronyms: default 9/10 (90.0%, min 0.9), names 1/3 (33.3%, min 0.3) - ok', 'failed': false
    });
    assert.deepEqual(resultLine(kinds, {'default': 0.91, 'names': 0.34}), {
        'line': 'heteronyms: default 9/10 (90.0%, min 0.91), names 1/3 (33.3%, min 0.34) - FAILED (default, names)', 'failed': true
    });

    // No minimum, or one that isn't a number, fails
    assert.equal(resultLine(kinds, {'default': 0}).failed, true);
    assert.equal(resultLine(kinds, {'default': 0, 'names': NaN}).failed, true);
});


test('heteronyms.missDifference', () => {
    assert.equal(missDifference('K AH0 N T EH1 N T', 'K AA1 N T EH0 N T'), 'another sound');
    assert.equal(missDifference('R EH0 K ER1 D', 'R EH1 K ER0 D'), 'stress alone');
    assert.equal(missDifference('Y UW1 Z', 'Y UW1 S'), 'S or Z alone');
    assert.equal(missDifference('Y UW1 Z D', 'Y UW1 S'), 'another sound');
    assert.equal(missDifference(null, 'Y UW1 S'), 'another sound');
});


test('heteronyms.examLines', () => {
    const item = (word, text, clue, decides, firm = true) => ({word, text, clue, decides, firm, 'kind': 'exam', 'accept': ['Y UW1 S']});
    const items = [
        {'kind': 'default', 'word': 'lead', 'text': 'Other.'},
        item('use', 'One.', 'near', 'grammar'), item('use', 'Two.', 'near', 'meaning'), item('abuse', 'Three.', 'far', 'grammar'),
        item('use', 'Four.', 'far', 'grammar', false), item('close', 'Five.', 'far', 'meaning')
    ];
    const misses = [
        {...items[0], 'phones': 'L'}, {...items[1], 'phones': 'Y UW1 Z'}, {...items[3], 'phones': 'Y UW0 S'}, {...items[4], 'phones': 'Y'},
        {...items[5], 'phones': 'Y'}
    ];
    assert.deepEqual(examLines(items, misses), [
        'exam     near: 1 of 2, far: 0 of 3, grammar: 0 of 3, meaning: 1 of 2',
        'exam     misses by word: use 2, abuse 1, close 1',
        'exam     misses: 4 - 1 plain, 3 close (stress alone 1, S or Z alone 1, said either way 1)'
    ]);

    // No exam
    assert.deepEqual(examLines(items.slice(0, 1), misses.slice(0, 1)), []);
});


test('heteronyms', async (context) => {
    // The package's G2P on two small sets - a right reading of each kind, and wrong ones (a reading "cat" doesn't have)
    const directory = temporaryDirectory(context);
    const right = {'accept': ['K AE1 T'], 'reject': []};
    const wrong = {'accept': ['K AA1 T'], 'reject': ['K AE1 T']};
    const item = (kind, text, reading) => ({kind, text, 'word': 'cat', ...reading});
    const exam = {'clue': 'near', 'decides': 'grammar', 'firm': true};
    const sets = ['regression.json', 'exam.json'].map((name) => join(directory, name));
    writeFileSync(sets[0], JSON.stringify([item('default', 'The cat.', right), item('names', 'A cat.', wrong)]));
    writeFileSync(sets[1], JSON.stringify([{...item('exam', 'My cat.', right), ...exam}, {...item('exam', 'Your cat.', wrong), ...exam}]));
    const run = async (args) => {
        const stdout = captureStream();
        return [await main(args, {stdout, sets}), stdout.text];
    };

    // Below the default minimums - the misses listed
    const failed = 'heteronyms: default 1/1 (100.0%, min 0.9), names 0/1 (0.0%, min 0.93), exam 1/2 (50.0%, min 0.8)' +
        ' - FAILED (names, exam)\n';
    const examMiss = '  exam     cat        K AE1 T                want K AA1 T: Your cat.\n';
    const shown = '  names    cat        K AE1 T                want K AA1 T: A cat.\n';
    const examReport = '  exam     near: 1 of 2, far: 0 of 0, grammar: 1 of 2, meaning: 0 of 0\n' +
        '  exam     misses by word: cat 1\n' +
        '  exam     misses: 1 - 1 plain, 0 close (stress alone 0, S or Z alone 0, said either way 0)\n';
    assert.deepEqual(await run([]), [1, failed]);
    assert.deepEqual(await run(['--show']), [1, failed + shown + examReport]);
    assert.deepEqual(await run(['--show', '--show-exam']), [1, failed + shown + examMiss + examReport]);

    // The minimums' options, with a G2P module
    assert.deepEqual(await run(['-m', 'lib/models/g2pModel.js', '--min-names', '0', '--min-exam', '0.5']),
        [0, 'heteronyms: default 1/1 (100.0%, min 0.9), names 0/1 (0.0%, min 0), exam 1/2 (50.0%, min 0.5) - ok\n']);
});


test('heteronyms, command line', async (context) => {
    // Every regression set, with a module cut to a letter a word (the shipped one takes seconds) - each kind scored, and failed
    const modulePath = join(temporaryDirectory(context), 'g2pModel.js');
    const shipped = JSON.stringify(new URL('../lib/models/g2pModel.js', import.meta.url).href);
    writeFileSync(modulePath, `import {g2pModel as shipped} from ${shipped};\n` +
        'export const g2pModel = {...shipped, "maxLetters": 1, "context": {...shipped.context, "window": 0}};\n');
    const {status, stdout, stderr} = await runTool('tools/heteronyms.js', ['-m', modulePath, '--min-default', '1', '--min-exam', '1']);
    assert.deepEqual([status, stderr], [1, '']);
    const totals = {};
    for (const {kind} of regressionItems) {
        totals[kind] = (totals[kind] ?? 0) + 1;
    }
    const [, line, failed] = stdout.match(/^heteronyms: (.*) - FAILED \((.*)\)\n$/);
    assert.deepEqual(line.split('), ').map((part) => part.replace(/ \d+\/(\d+) .*$/, ' $1')),
        Object.entries(totals).map(([kind, total]) => `${kind} ${total}`));
    assert(failed.split(', ').includes('default') && failed.split(', ').includes('exam'));
});
