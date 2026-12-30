// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The performance lab's page (tools/perf/lab.js) - its commands from a fake backend, its workers fakes (testPerfLabPipe.js
// and testPerfLabWorker.js test the real ones)

import {afterEach, mock, test} from 'node:test';
import {openPage, setGlobals, settle, until} from './pageHelpers.js';
import {strict as assert} from 'node:assert';


// The page
const {window} = openPage('tools/perf/index.html', 'http://localhost:8765/', ['document', 'localStorage', 'window']);
const {document, localStorage} = window;
const statusText = () => document.getElementById('status').textContent;
const logLines = () => document.getElementById('log').textContent.trim().split('\n').map((line) => line.replace(/^\d\S*(?:\s[AP]M)? /, ''));
let reloads = 0;
setGlobals({
    'navigator': {'userAgent': 'Test Phone'}, 'screen': {'width': 390, 'height': 844}, 'devicePixelRatio': 3,
    'location': {'reload': () => {
        reloads += 1;
    }}
});
const device = {'agent': 'Test Phone', 'cores': null, 'memory': null, 'screen': '390x844@3', 'visible': document.visibilityState};


// The backend - the commands it answers the page's polls with (an error - it can't be reached), and the results posted
let answerPoll = null;
const polls = [];
const results = [];
setGlobals({'fetch': (url, options) => {
    if (options.method === 'POST') {
        assert.equal(url, '/api/result');
        results.push(JSON.parse(options.body));
        return Promise.resolve(new Response('{}'));
    }
    polls.push([url, options]);
    return new Promise((resolve, reject) => {
        answerPoll = (command) => {
            answerPoll = null;
            if (command instanceof Error) {
                reject(command);
            } else {
                resolve(new Response(JSON.stringify(command)));
            }
        };
    });
}});


// The workers - each answers its message with answerWorker's: {data} its message, or {error} its error event
const workers = [];
let answerWorker = null;
setGlobals({'Worker': class {
    constructor(url, options) {
        this.url = String(url).split('/').at(-1);
        this.options = options;
        this.terminated = false;
        workers.push(this);
    }

    postMessage(message, transfer) {
        this.message = message;
        this.transfer = transfer;
        const answer = answerWorker(this);
        if ('error' in answer) {
            this.onerror({'message': answer.error});
        } else {
            this.onmessage({'data': answer.data});
        }
    }

    terminate() {
        this.terminated = true;
    }
}});


// Run a command - the result posted for it
async function run(command) {
    const count = results.length;
    await until(() => answerPoll !== null);
    answerPoll(command);
    await until(() => results.length > count);
    return results.at(-1);
}


const {clientId} = await import('../tools/perf/lab.js');
const client = localStorage.getItem('perfLabClient');
afterEach(() => workers.splice(0));


test('clientId', () => {
    assert.match(client, /^client-[a-z0-9]{1,6}$/);
    assert.equal(clientId(), client);

    // Without storage, a new one each time
    setGlobals({'localStorage': {'getItem': () => {
        throw new Error('unavailable');
    }}});
    assert.match(clientId(), /^client-[a-z0-9]{1,6}$/);
    assert.notEqual(clientId(), client);
    setGlobals({localStorage});
});


test('lab, polling', async () => {
    assert.deepEqual(logLines(), ['started - Test Phone']);
    assert.equal(statusText(), `${client} - waiting for a command`);
    assert.match(polls[0][0], new RegExp(`^/api/next\\?client=${client}&t=\\d+$`));
    assert.deepEqual(polls[0][1], {'cache': 'no-store'});

    // No command, then no backend - tried again in 2 seconds
    answerPoll({'type': 'none'});
    await until(() => polls.length === 2);
    mock.timers.enable({'apis': ['setTimeout']});
    answerPoll(new Error('Load failed'));
    await settle();
    assert.equal(statusText(), `${client} - can't reach the backend (Load failed) - retrying`);
    mock.timers.tick(1999);
    await settle();
    assert.equal(polls.length, 2);
    mock.timers.tick(1);
    await settle();
    assert.equal(polls.length, 3);
    mock.timers.reset();
    assert.equal(statusText(), `${client} - waiting for a command`);
});


test('lab, info', async () => {
    assert.deepEqual(await run({'id': 1, 'type': 'info'}), {client, device, 'command': 1, 'type': 'info', 'result': device});
    assert.equal(logLines()[0], 'command 1: info');
    const {error} = await run({'id': 2, 'type': 'dance'});
    assert.equal(error, 'unknown command dance');
    await until(() => logLines()[0] === 'command 2 failed: unknown command dance');
});


test('lab, a timing', async () => {
    // In a worker, by default
    const timing = {'lib': '/lib', 'passes': 2, 'speedCheck': {'ms': 4}, 'runs': [
        {'pass': 0, 'voice': 'male', 'text': 0, 'stream': {'streamSpeed': 1}},
        {'pass': 1, 'voice': 'male', 'text': 0, 'stages': {'networkSpeed': 20, 'renderSpeed': 30}},
        {'pass': 1, 'voice': 'male', 'text': 1, 'stream': {'streamSpeed': 12}}
    ]};
    answerWorker = () => ({'data': {'type': 'result', 'result': timing}});
    const {result} = await run({'id': 3, 'type': 'timing', client, 'passes': 2});
    assert.deepEqual([result.where, result.runs, Number.isInteger(result.wallMs)], ['worker', timing.runs, true]);
    assert.deepEqual(workers.map(({url, options, message, terminated}) => ({url, options, message, terminated})),
        [{'url': 'labworker.js', 'options': {'type': 'module'}, 'message': {'id': 3, 'type': 'timing', client, 'passes': 2},
            'terminated': true}]);
    assert.equal(logLines()[0], 'timing /lib: male/0: network 20x render 30x; male/1:  stream 12x (speed check 4 ms)');

    // On the page's main thread
    const lib = new URL('../lib', import.meta.url).href;
    const {'result': main} = await run({'id': 4, 'type': 'timing', 'where': 'main', lib, 'texts': ['Hi.'], 'passes': 1});
    assert.deepEqual([main.where, main.lib, main.runs.length, workers.length], ['main', lib, 1, 1]);
    assert.equal(logLines()[0].startsWith(`timing ${lib}: male/0: network ${main.runs[0].stages.networkSpeed}x`), true);

    // One that fails, in the worker or loading it
    const failure = async (answer) => {
        answerWorker = () => answer;
        const {error} = await run({'id': 5, 'type': 'timing'});
        assert.equal(workers.at(-1).terminated, true);
        return error;
    };
    assert.equal(await failure({'data': {'type': 'error', 'message': 'no voice'}}), 'no voice');
    assert.equal(await failure({'error': 'bad script'}), 'bad script');
    assert.equal(await failure({'error': ''}), 'worker error');
});


test('lab, a pipeline', async () => {
    // Two pipelines - 10 seconds of audio each, in 2 and 4 seconds
    const done = (worker) => {
        const second = workers.indexOf(worker) >= 2;
        return {'data': worker.message.role === 'network' ? {'type': 'done', 'networkMs': 1000} :
            {'type': 'done', 'audio': 10, 'wallMs': second ? 4000 : 2000, 'renderMs': 500, 'firstMs': second ? 90.6 : 80}};
    };
    answerWorker = done;
    const {result} = await run({'id': 6, 'type': 'pipeline', 'pipelines': 2, 'lib': '/lib2', 'texts': ['Hi.'], 'voice': 'amy'});
    assert.deepEqual(result, {'pipelines': 2, 'audio': 20, 'aggregateSpeed': 5, 'pipelineSpeeds': [5, 2.5], 'networkSpeeds': [10, 10],
        'renderSpeeds': [20, 20], 'firstMs': [80, 91]});
    assert.equal(logLines()[0], 'pipeline 2: aggregate 5x, each 5 2.5x');
    assert.deepEqual(workers.map((worker) => [worker.url, worker.message.role, worker.terminated]), [
        ['labpipe.js', 'render', true], ['labpipe.js', 'network', true], ['labpipe.js', 'render', true], ['labpipe.js', 'network', true]
    ]);
    const [{message, transfer}] = workers;
    assert.deepEqual([message.lib, message.texts, message.voice, transfer], ['/lib2', ['Hi.'], 'amy', [message.port]]);

    // By default one, of the package's lib and the default texts - and one that fails
    workers.splice(0);
    const defaults = await run({'id': 7, 'type': 'pipeline'});
    assert.equal(defaults.result.pipelines, 1);
    assert.deepEqual([workers[0].message.lib, workers[0].message.texts.length, workers[0].message.voice], ['/lib', 2, 'male']);
    answerWorker = () => ({'error': 'bad script'});
    assert.equal((await run({'id': 8, 'type': 'pipeline'})).error, 'bad script');
    answerWorker = () => ({'error': ''});
    assert.equal((await run({'id': 9, 'type': 'pipeline'})).error, 'worker error');
});


test('lab, timings in parallel', async () => {
    // Each worker's 6 seconds of audio in 2 seconds of work - 3 times real time
    answerWorker = () => ({'data': {'type': 'result', 'result': {'runs': [
        {'stream': {'audio': 4, 'streamMs': 1500}}, {'stream': {'audio': 2, 'streamMs': 500}}
    ]}}});
    const {result} = await run({'id': 10, 'type': 'parallel', 'workers': 3, 'voices': ['amy']});
    assert.deepEqual([result.workers, result.audio, result.perWorkerSpeed, result.results.length], [3, 18, 3, 3]);
    assert.ok(result.aggregateSpeed > 0);
    assert.deepEqual(workers.map((worker) => worker.message), Array(3).fill(
        {'id': 10, 'type': 'parallel', 'workers': 3, 'voices': ['amy'], 'stages': false}
    ));
    assert.equal(logLines()[0], `parallel 3: aggregate ${result.aggregateSpeed}x, each 3x`);
    assert.equal((await run({'id': 11, 'type': 'parallel'})).result.workers, 2);
});


test('lab, a bench', async () => {
    answerWorker = () => ({'data': {'type': 'result', 'result': {'speedCheck': [9, 3]}}});
    const {result} = await run({'id': 12, 'type': 'bench', 'repeats': 1});
    assert.deepEqual([result.main.speedCheck.length, result.main.dot.length, result.worker], [1, 1, {'speedCheck': [9, 3]}]);
    assert.deepEqual(workers[0].message, {'id': 12, 'type': 'bench', 'repeats': 1, 'bench': true});
    assert.equal(logLines()[0], `bench: main speed check ${result.main.speedCheck[0]} ms; worker 9 3 ms`);
});


test('lab, the timing button', async () => {
    answerWorker = () => ({'data': {'type': 'result', 'result': {'lib': '/lib', 'passes': 1, 'speedCheck': {'ms': 4}, 'runs': []}}});
    document.getElementById('timing').click();
    assert.equal(statusText(), `${client} - running a local timing`);
    await until(() => logLines()[0] === 'timing /lib:  (speed check 4 ms)');
    answerWorker = () => ({'error': 'bad script'});
    document.getElementById('timing').click();
    await until(() => logLines()[0] === 'local timing failed: bad script');
});


test('lab, the tones', async () => {
    // A tone's nodes - each connected to the next, the oscillator played for a second
    const tones = [];
    const node = (kind, more = {}) => ({kind, 'to': null, 'connect': function connect(to) {
        this.to = to;
    }, ...more});
    setGlobals({'AudioContext': class {
        constructor() {
            Object.assign(this, {'state': 'suspended', 'currentTime': 5, 'destination': node('destination')});
        }

        resume() {
            this.state = 'running';
            return Promise.resolve();
        }

        createOscillator() {
            this.oscillator = node('oscillator', {'frequency': {}, 'times': [], 'start': () => this.oscillator.times.push('start'),
                'stop': (time) => this.oscillator.times.push(time)});
            tones.push(this.oscillator);
            return this.oscillator;
        }

        createGain() {
            this.gain = node('gain', {'gain': {}});
            return this.gain;
        }

        createMediaStreamDestination() {
            this.media = node('media', {'stream': 'the stream'});
            return this.media;
        }
    }});
    window.isSecureContext = false;
    const played = [];
    let refused = null;
    window.HTMLMediaElement.prototype.play = function play() {
        played.push([this.srcObject, this.hasAttribute('playsinline')]);
        return refused === null ? Promise.resolve() : Promise.reject(refused);
    };
    Object.defineProperty(window.HTMLMediaElement.prototype, 'srcObject', {'value': null, 'writable': true});

    // Straight to the output
    document.getElementById('toneDirect').click();
    await until(() => logLines()[0].startsWith('tone'));
    assert.equal(logLines()[0], 'tone: audio running, secure context false');
    const [direct] = tones;
    assert.deepEqual([direct.frequency.value, direct.to.gain.value, direct.to.to.kind, direct.times],
        [440, 0.3, 'destination', ['start', 6]]);
    assert.deepEqual(results.at(-1), {client, device, 'type': 'tone', 'route': 'direct', 'state': 'running', 'secure': false});
    assert.deepEqual(played, []);

    // Through a media element - playing, or refused
    document.getElementById('toneMedia').click();
    await until(() => logLines().includes('tone: media element playing'));
    assert.equal(tones[1].to.to.kind, 'media');
    assert.deepEqual(played, [['the stream', true]]);
    assert.equal(results.at(-1).route, 'media');
    refused = new Error('not allowed');
    document.getElementById('toneMedia').click();
    await until(() => logLines().includes('tone: media element refused (not allowed)'));
});


test('lab, reload', async () => {
    document.getElementById('reload').click();
    assert.equal(reloads, 1);

    // The command - its result posted, and the polling ends
    const count = polls.length;
    assert.deepEqual(await run({'id': 13, 'type': 'reload'}), {client, device, 'command': 13, 'type': 'reload'});
    await until(() => reloads === 2);
    await settle();
    assert.equal(polls.length, count);
});
