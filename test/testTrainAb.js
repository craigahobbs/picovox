// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {candidateTexts, main} from '../tools/trainab.js';
import {captureStream, repository, runTool, temporaryDirectory} from './toolHelpers.js';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {EventEmitter} from 'node:events';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {makeQuestions} from '../tools/trainabreport.js';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import {setImmediate} from 'node:timers';
import test from 'node:test';
import {voiceTable} from '../lib/synthesis.js';


// Make a staged voice lab - its trained voice the shipped one with the male and female voices' speakers exchanged
function makeLab(directory) {
    const lab = join(directory, 'lab');
    mkdirSync(join(lab, 'trained'), {'recursive': true});
    writeFileSync(join(lab, 'index.html'), 'the voice lab');
    writeFileSync(join(lab, 'lab.js'), 'the script');
    const shipped = JSON.stringify(pathToFileURL(join(repository, 'lib/models/voiceModel.js')).href);
    writeFileSync(join(lab, 'trained', 'voiceModel.js'), [
        `import {manifest as shipped} from ${shipped};`,
        `export {encoding, weights} from ${shipped};`,
        'const [{id: male}, {id: female}] = shipped.speakers;',
        'const ids = new Map([[male, female], [female, male]]);',
        'export const manifest = {...shipped, "speakers": shipped.speakers.map((row) => ({...row, "id": ids.get(row.id) ?? row.id}))};',
        ''
    ].join('\n'));
    return lab;
}


// Start the A/B - {url, stdout, status (a Promise of the exit status), opened (the browser's commands)}
async function start(args, options = {}) {
    const stdout = captureStream();
    const opened = [];
    const run = (command, commandArgs) => {
        const child = Object.assign(new EventEmitter(), {'unref': () => opened.push([command, commandArgs])});
        setImmediate(() => child.emit('error', new Error('no browser')));
        return child;
    };
    const status = main(['--port', '0', ...args], {stdout, 'texts': ['Yes.', 'No.'], 'platform': 'darwin', run, ...options});
    let url = null;
    while (url === null) {
        await new Promise((resolve) => {
            setImmediate(resolve);
        });
        url = stdout.text.match(/http:\/\/localhost:\d+\//);
    }
    return {'url': url[0], stdout, status, opened};
}


// Post to the A/B's API - the response's status (the connection closed, so it doesn't outlive the server)
async function post(url, path, body = '{}') {
    return (await fetch(`${url}api/${path}`, {'method': 'POST', body, 'headers': {'Connection': 'close'}})).status;
}


test('trainab.candidateTexts', () => {
    // The panel's Harvard sentences, then the recipe's samples
    const {texts} = JSON.parse(readFileSync('tools/panel-texts.json', 'utf8'));
    const {samples} = JSON.parse(readFileSync('train/data/train.json', 'utf8'));
    const harvard = texts.filter(({kind}) => kind === 'harvard');
    assert(harvard.length > 0 && harvard.length < texts.length);
    assert.deepEqual(candidateTexts(), [...harvard, ...samples.texts].map(({text}) => text));
});


test('trainab', async (context) => {
    const directory = temporaryDirectory(context);
    const out = join(directory, 'listen');
    const args = ['--lab', makeLab(directory), '--out', out];
    const readOut = (name) => JSON.parse(readFileSync(join(out, name), 'utf8'));

    // The first round - each voice's trial and three repeats, only the exchanged voices' frames differing
    const count = voiceTable.length + 3;
    const first = await start(args);
    const questions = readOut('questions.json');
    assert.equal(questions.length, count);
    assert(questions.every(({round}) => round === 1));
    assert.deepEqual(new Set(questions.map(({voice}) => voice)), new Set(voiceTable.map(({key}) => key)));
    for (const {voice, text, difference} of questions) {
        assert.equal(difference > 0, voice === 'male' || voice === 'female', voice);
        assert(['Yes.', 'No.'].includes(text));
    }
    const largest = Math.max(...questions.map(({difference}) => difference)).toFixed(3);
    assert.match(first.stdout.text, new RegExp([
        '^make train-check: choosing the trials - where the voices differ most, of ' +
            `${2 * voiceTable.length} \\(${voiceTable.length} voices, 2 texts\\)`,
        `make train-check: chose ${voiceTable.length} trials in \\d+ s - their frames' differences 0\\.000 to ${largest}`,
        `make train-check: the blind A/B - ${count} trials \\(about ${Math.ceil(count / 4)} minutes\\) at ${first.url} - .*\n$`
    ].join('\n')));

    // The browser opened (and one that can't be is no error), the lab's files, and the API
    assert.deepEqual(first.opened, [['open', [first.url]]]);
    const getText = async (path) => (await fetch(first.url + path)).text();
    assert.equal(await getText(''), 'the voice lab');
    assert.equal(await getText('lab.js'), 'the script');
    assert.deepEqual(JSON.parse(await getText('api/questions')), questions);
    assert.deepEqual(JSON.parse(await getText('api/answers')), {});
    assert.equal(await post(first.url, 'answers/other'), 404);
    assert.equal((await fetch(first.url, {'method': 'PUT'})).status, 405);

    // An answer that isn't JSON, and a question's id that isn't escaped right - refused, and the server is still up
    assert.equal(await post(first.url, `answers/${questions[0].id}`, 'not JSON'), 400);
    assert.equal(await post(first.url, 'answers/%', '{"version": "trained"}'), 400);
    assert.deepEqual(JSON.parse(await getText('api/answers')), {});
    assert(!existsSync(join(out, 'answers.json')));

    // An answer, saved - then Ctrl-C, and the report so far
    assert.equal(await post(first.url, `answers/${questions[0].id}`, '{"version": "trained"}'), 200);
    assert.deepEqual(readOut('answers.json'), {[questions[0].id]: {'version': 'trained'}});
    assert.deepEqual(JSON.parse(await getText('api/answers')), {[questions[0].id]: {'version': 'trained'}});
    process.listeners('SIGINT').at(-1)();
    assert.equal(await first.status, 130);
    assert(first.stdout.text.includes(`\nmake train-check: stopped - ${count - 1} trials unanswered (make train-check resumes)\n` +
        `The blind A/B - 1 of ${count} trials answered\n`));
    assert.equal(readOut('report.json').answered, 1);

    // A rerun resumes - until every trial is answered (no program opens a browser here, and the summary has no shipped row)
    const summary = join(directory, 'summary.json');
    const trained = {'name': 'voice', 'wer': 4.5, 'gap': 20};
    writeFileSync(summary, JSON.stringify({'name': 'voice', 'against': 'baseline', 'rows': [trained]}));
    const second = await start([...args, '--summary', summary], {'platform': 'win32'});
    assert.deepEqual(second.opened, []);
    assert(second.stdout.text.startsWith(`make train-check: the blind A/B - ${count - 1} trials`));
    for (const {id} of questions.slice(1)) {
        assert.equal(await post(second.url, `answers/${id}`, '{"version": "shipped"}'), 200);
    }
    assert.equal(await second.status, 0);
    const report = readOut('report.json');
    assert.deepEqual([report.answered, report.trained, report.shipped, report.recommendation.action], [count, 1, count - 1, 'keep']);
    assert(second.stdout.text.endsWith(`Recommendation: ${report.recommendation.text}\n`));
    assert(!second.stdout.text.includes('listener panel'));

    // Another rerun starts the next round - finished early, it's dropped (the browser not opened, and the panel's scores)
    writeFileSync(summary, JSON.stringify(
        {'name': 'voice', 'against': 'baseline', 'rows': [trained, {'name': 'baseline', 'wer': 5, 'gap': 25}]}
    ));
    const third = await start([...args, '--summary', summary, '--open', 'false']);
    assert.deepEqual(third.opened, []);
    assert.deepEqual(readOut('questions.json').map(({round}) => round), [...questions.map(() => 1), ...questions.map(() => 2)]);
    assert.equal(await post(third.url, 'finish'), 200);
    assert.equal(await third.status, 0);
    assert.deepEqual(readOut('questions.json'), questions);
    assert(third.stdout.text.includes('make train-check: finished early - no audible difference\nThe blind A/B - '));
    assert(third.stdout.text.includes('the listener panel: WER 4.50% (shipped 5.00%), gap to the source 20 (shipped 25)\n'));

    // A round that hasn't started is chosen again
    writeFileSync(join(out, 'questions.json'), JSON.stringify([...questions, {'id': 'r2-1', 'round': 2}]));
    const fourth = await start(args);
    assert.equal(readOut('questions.json').filter(({id}) => id === 'r2-1').length, 1);
    assert.equal(readOut('questions.json').length, 2 * count);
    assert.equal(await post(fourth.url, 'finish'), 200);
    assert.equal(await fourth.status, 0);
});


test('trainab, usage', async () => {
    const usage = {'message': 'usage: node tools/trainab.js --lab DIR --out DIR [--summary PATH] [--port PORT] [--open false]'};
    await assert.rejects(main(['--other', 'value']), usage);
    await assert.rejects(main(['--lab']), usage);
});


test('trainab, command line', async (context) => {
    // A started round - stopped with Ctrl-C, then finished early from the page (its response sent before the exit)
    const directory = temporaryDirectory(context);
    const trials = ['male', 'amy'].map((voice) => ({voice, 'text': 'Yes.', 'difference': 1}));
    const questions = makeQuestions({trials, 'round': 1, 'repeats': 0});
    writeFileSync(join(directory, 'questions.json'), JSON.stringify(questions));
    writeFileSync(join(directory, 'answers.json'), JSON.stringify({[questions[0].id]: {'version': 'trained'}}));
    const args = ['--out', directory, '--port', '0', '--open', 'false'];
    const statuses = [];
    const runUntilListening = (action) => runTool('tools/trainab.js', args, {'onOutput': (text, child) => {
        const url = text.match(/^.* at (http:\S+)/);
        if (url !== null && !statuses.includes(url[1])) {
            statuses.push(url[1]);
            action(url[1], child);
        }
    }});
    const stopped = await runUntilListening((_url, child) => child.kill('SIGINT'));
    assert.deepEqual([stopped.status, stopped.stderr], [130, '']);
    assert.match(stopped.stdout, /\nmake train-check: stopped - 1 trials unanswered/);
    let response = null;
    const finished = await runUntilListening((url) => {
        response = post(url, 'finish');
    });
    assert.equal(await response, 200);
    assert.deepEqual([finished.status, finished.stderr], [0, '']);
    assert.match(finished.stdout, /finished early - no audible difference\nThe blind A\/B - 1 of 1 trials answered\n/);
});
