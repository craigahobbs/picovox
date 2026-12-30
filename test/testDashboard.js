// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The training dashboard's page (tools/dashboard/dashboard.js) - one page, refreshed as make train's files change

import {mock, test} from 'node:test';
import {openPage, setGlobals, settle} from './pageHelpers.js';
import {strict as assert} from 'node:assert';


// The clock - noon (local time) of a day, the next day for each test
let day = 0;
const dateText = () => `2026-0${5 + Math.floor(day / 28)}-${String(1 + day % 28).padStart(2, '0')}`;
const at = (clock) => new Date(`${dateText()}T${clock}:00`).getTime();
mock.timers.enable({'apis': ['setTimeout', 'Date'], 'now': at('12:00')});


// A time as the page shows it
const shown = (clock) => new Date(at(clock)).toLocaleTimeString([], {'hour': 'numeric', 'minute': '2-digit'});


// A number as the page shows it
const count = (value) => value.toLocaleString();


// The page
const {window, dom, errors} = openPage('tools/dashboard/index.html', 'http://localhost:8000/tools/dashboard/',
    ['document', 'localStorage', 'getComputedStyle', 'window']);
const {document, localStorage} = window;
const byId = (id) => document.getElementById(id);
const texts = (root, selector) => [...root.querySelectorAll(selector)].map((element) => element.textContent);


// The page's elements are 400 by 200 (a log's text 1000 high), and its canvases each record their latest drawing - [name,
// ...arguments], or [name, value] for a property's
const sizes = {'clientWidth': 400, 'clientHeight': 200, 'scrollHeight': 1000};
for (const [name, size] of Object.entries(sizes)) {
    Object.defineProperty(window.HTMLElement.prototype, name, {'configurable': true, 'get': () => size});
}
window.HTMLCanvasElement.prototype.getContext = function getContext() {
    const drawing = [];
    this.drawing = drawing;
    return new Proxy({}, {
        'get': (_target, name) => (...args) => {
            drawing.push([name, ...args]);
            return {'width': 6 * String(args[0]).length};
        },
        'set': (_target, name, value) => {
            drawing.push([name, value]);
            return true;
        }
    });
};
const drawn = (canvas, name) => canvas.drawing.filter((call) => call[0] === name).map((call) => call.slice(1));
const labels = (canvas) => drawn(canvas, 'fillText').map(([text]) => text);


// The utilization chart's line at now - drawn from its top to its time axis, dashed
const nowLines = (canvas) => {
    const from = canvas.drawing.findIndex(([name]) => name === 'setLineDash');
    return canvas.drawing.slice(from).filter(([name]) => name === 'moveTo' || name === 'lineTo');
};


// The animation frames requested, and run
let frames = [];
function runFrames() {
    const callbacks = frames;
    frames = [];
    callbacks.forEach((callback) => callback());
}


// The served files - path in the repository -> {text, modified (ms)}; the requests made - [path, options]
const files = new Map();
let requests = [];
let offline = false;
let connected = Promise.resolve();
const root = new URL('../', import.meta.url).href;
async function fetchFile(url, options) {
    const path = String(url).slice(root.length);
    requests.push([path, options]);
    await connected;
    if (offline) {
        throw new TypeError('fetch failed');
    }
    const file = files.get(path);
    if (!file) {
        return new Response('', {'status': 404});
    }
    const lastModified = file.modified === null ? null : new Date(file.modified).toUTCString();
    if (lastModified !== null && options.headers?.['If-Modified-Since'] === lastModified) {
        return new Response(null, {'status': 304});
    }
    const headers = lastModified === null ? {} : {'Last-Modified': lastModified, 'Date': new Date().toUTCString()};
    return new Response(file.text, {headers});
}
setGlobals({'fetch': fetchFile, 'requestAnimationFrame': (callback) => frames.push(callback)});


// The page's interval - its callback and its milliseconds
let interval;
setGlobals({'setInterval': (callback, ms) => {
    interval = [callback, ms];
}});


// Serve a file, changed at a time (default - now)
const serve = (path, text, modified = Date.now()) => (
    files.set(path, {'text': typeof text === 'string' ? text : JSON.stringify(text), modified})
);
const lines = (...items) => items.map((item) => (typeof item === 'string' ? item : JSON.stringify(item))).join('\n');


// The page's next refresh - a second later, or as the clock reaches a time
async function refresh(clock = null) {
    if (clock !== null) {
        mock.timers.setTime(at(clock) - 1000);
    }
    mock.timers.tick(1000);
    await settle();
    runFrames();
}


// The stage manifest - a small make train
const stage = (name, group, on, minutes, needs, more = {}) => (
    {'stage': name, group, 'title': `The ${name} stage`, on, minutes, needs, ...more}
);
const manifest = {
    'target': 'train',
    'firstRun': {'stage': 'data', 'pattern': '^generate: (\\d+) clips$'},
    'targets': {
        'train': ['g2p', 'heteronyms', 'package', 'samples-reference', 'samples-voice-b'],
        'train-g2p': ['g2p', 'heteronyms'],
        'train-voice': ['package', 'samples-reference', 'samples-voice-b']
    },
    'stages': [
        stage('data', 'Data', 'cpu', 5, [], {'firstMinutes': 65, 'progress': {'phases': [
            {'name': 'generate', 'header': '^generate: (\\d+) clips$', 'step': '^  (\\d+)/(\\d+) clips, (\\d+) s$', 'secondsEach': 6}
        ]}}),
        stage('context-network', 'G2P', 'cpu', 60, ['data'], {'progress': {'log': 'context/train.log', 'pattern': '^trained', 'total': 4}}),
        stage('heteronyms', 'G2P', 'cpu', 1, ['data']),
        stage('g2p', 'G2P', 'cpu', 4, ['context-network']),
        stage('baseline-eval', 'Voice', 'gpu', 2, ['data']),
        stage('voice-a', 'Voice', 'gpu', 40, ['data'], {'run': 'voice-a', 'recipe': 'voice.a', 'after': ['baseline-eval']}),
        stage('voice-b', 'Voice', 'gpu', 30, ['voice-a'], {'run': 'voice-b', 'recipe': 'voice.b'}),
        stage('voice-eval', 'Voice', 'gpu', 4, ['voice-b', 'baseline-eval']),
        stage('package', 'Package', 'cpu', 1, ['voice-eval']),
        stage('samples-reference', 'Samples', 'cpu', 1, ['data'], {'samples': 'reference'}),
        stage('samples-voice-b', 'Samples', 'cpu', 1, ['voice-eval'], {'samples': 'voice-b'})
    ]
};
const recipe = {
    'voice': {'a': {'steps': 15000, 'stop': 200}, 'b': {'steps': 100}},
    'samples': {'texts': [
        {'key': 'ishmael', 'label': 'Moby-Dick', 'text': 'Call me Ishmael.'}, {'key': 'unused', 'label': 'Unused', 'text': 'None.'}
    ]}
};


// Stage events - [stage, event, clock, more]; and utilization samples - [clock, cpu, gpu, mem, system, power in, thermal]
const eventLines = (target, ...events) => lines(
    {'event': 'target', 'target': target[0], 'time': at(target[1]) / 1000},
    ...events.map(([name, event, clock, more]) => ({'stage': name, event, 'time': at(clock) / 1000, ...more}))
);
const span = (name, start, end) => [[name, 'start', start], [name, 'end', end]];
const utilHeader = 'time cpu_busy% gpu% mem_used% system_w power_in_w thermal stages';
const utilLines = (...samples) => lines(
    utilHeader, ...samples.map(([clock, ...values]) => `${dateText()}T${clock}:00 ${values.join(' ')} -`)
);


// Replace the served files with a make train's - its bookkeeping at noon: train since 11:00, the data, the baseline, and
// the heteronyms done, voice A and the context network running
function serveRun() {
    files.clear();
    serve('train/data/train-stages.json', manifest);
    serve('train/data/train.json', recipe);
    serve('build/train/stages.jsonl', eventLines(['train', '11:00'],
        ...span('data', '11:00', '11:05'), ...span('baseline-eval', '11:05', '11:07'), ...span('heteronyms', '11:05', '11:06'),
        ['context-network', 'start', '11:10'], ['voice-a', 'start', '11:10']));
    serve('build/train/util.log', utilLines(
        ['11:00', 90, 0, 50, 60, 70, 0], ['11:02', 80, 5, 50, 60, 70, 1],
        ['11:30', 40, 95, 50, 60, 70, 2], ['11:32', 30, 100, 61.4, 60, 70, 0]
    ));
    serve('build/train/context/train.log', 'trained 1\nstep 5\ntrained 2\n');
    serve('build/train/logs/data.log', 'data log\n', at('11:05'));
    serve('build/train/logs/context-network.log', 'training the context network\n');
    serve('build/train/logs/heteronyms.log', 'check: the 12 relabeled words are the committed ones\n', at('11:06'));
    serve('build/train/logs/baseline-eval.log', 'gpulock: waiting for the GPU\ngpulock: acquired\n', at('11:07'));
    serve('build/train/logs/voice-a.log', 'model: 61234 parameters\n15000 steps from 0\n');
    serve('build/train/runs/voice-a/log.jsonl', lines(
        {'train': {'step': 50, 'total': 4, 'spectral': 2, 'lr': 0.001, 'secondsPerStep': 2}},
        {'val': {'step': 50, 'total': 5, 'f0Cents': 150}},
        {'train': {'step': 100, 'total': 3, 'spectral': 1, 'lr': 0.001, 'secondsPerStep': 2, 'critic': 0.5}},
        '', '{"train": {"step": 1'
    ));
}


// The stages' rows - {stage: [class, icon, percent, bar, line]}; and the groups' - {group: [class, facts, bar, now, count]}
const rowOf = (item) => [item.className, ...texts(item, '.icon, .facts'), item.querySelector('.bar > div')?.style.width,
    item.querySelector('.progress-line').textContent];
const stageRows = () => Object.fromEntries([...document.querySelectorAll('#trainStages .step')].map((item) => [
    item.querySelector('.stage-name').textContent, rowOf(item)
]));
const groupRows = () => Object.fromEntries([...document.querySelectorAll('#trainStages .phase')].map((group) => [
    group.querySelector('h3').textContent,
    [group.className, group.querySelector('.facts').textContent, group.querySelector('.bar > div').style.width,
        ...texts(group, '.phase-now, .phase-count')]
]));
const gateRows = () => [...document.querySelectorAll('#trainGates .step')].map((item) => [
    item.className, ...texts(item, '.icon, .facts, .progress-line')
]);
const cards = () => [...document.querySelectorAll('#trainRuns .run')].map((card) => [
    card.getAttribute('aria-pressed'), ...texts(card, '.run-name, .pill'), card.querySelector('.bar > div').style.width,
    ...(card.querySelector('.facts > div') ? texts(card, '.facts > div') : texts(card, '.facts'))
]);



// A new day's noon - the served files as the test changes them (default - a running make train's), and the page refreshed
async function begin(change = () => null) {
    day += 1;
    mock.timers.setTime(at('12:00') - 1000);
    serveRun();
    change();
    await refresh();
}


// The page opens on a running make train, with the Logs tab, an expanded log, and a closed group of stages, and voice B's
// curves remembered - its tab, and its Train tab, before the server's first answer
localStorage.setItem('training-dashboard-tab-v1', 'logs');
localStorage.setItem('training-dashboard-expanded-logs-v1', '["make train: logs/data.log"]');
localStorage.setItem('training-dashboard-train-groups-v1', '{"G2P": false}');
localStorage.setItem('training-dashboard-train-run-v1', 'voice-b');
serveRun();
let connect;
connected = new Promise((resolve) => {
    connect = resolve;
});
const {parseStoredList} = await import('../tools/dashboard/dashboard.js');
const selectedTab = () => document.querySelector('.tabs [aria-selected="true"]').id;
const opened = [selectedTab()];
byId('tab-train').click();
opened.push(byId('trainFacts').textContent);
byId('tab-logs').click();
connect();
await settle();
runFrames();


test('parseStoredList', () => {
    assert.deepEqual(parseStoredList(null), []);
    assert.deepEqual(parseStoredList('["a", "b"]'), ['a', 'b']);
    assert.deepEqual(parseStoredList('{"a": 1}'), []);
    assert.deepEqual(parseStoredList('["a"'), []);
});


test('dashboard, opened', () => {
    // The remembered tab, then the Train tab - a make train is running
    assert.deepEqual(opened, ['tab-logs', 'loading...']);
    assert.equal(selectedTab(), 'tab-train');
    assert.equal(window.location.hash, '#train');
    assert.deepEqual(texts(byId('logs'), '.log.expanded h3 > span'), ['make train: logs/data.log · updated 55 min ago']);
    assert.deepEqual([...document.querySelectorAll('#trainStages .phase')].map((group) => group.open), [true, false, true, true, true]);
    assert.deepEqual(cards().map((card) => card[0]), ['false', 'true']);
    document.querySelector('#trainRuns .run').click();
    assert.match(byId('updated').textContent, /^Updated .* · every second$/);
    assert.equal(document.querySelector('#utilTitle .help-button').title.startsWith('How busy the machine is over the run'), true);
    assert.deepEqual(texts(byId('utilLegend'), 'span'), ['CPU busy %', 'GPU utilization %', 'GPU idle (shaded)', 'GPU stage', 'CPU stage']);
});


test('dashboard, a running make train', async () => {
    await begin();

    // The context network, half done in 50 minutes, has 50 left, and then the G2P's 4 - the critical path. Voice A has 100
    // steps left at 2 seconds a step, and half a minute.
    assert.equal(byId('trainTitle').firstChild.nodeValue, 'make train');
    assert.equal(byId('trainFacts').textContent,
        `running · started ${shown('11:00')} (60 min ago) · ETA ${shown('12:54')} (54 min left) · build/train`);
    assert.equal(byId('subtitle').textContent, 'PicoVox - make train (build/train/)');
    assert.equal(byId('trainPath').textContent, 'critical path 53%: ✓ data → ● context-network → ○ g2p');
    assert.equal(byId('trainBar').style.width, '52.6%');
    assert.equal(byId('tabFactTrain').textContent, `context-network, voice-a · ETA ${shown('12:54')}`);

    const rows = stageRows();
    assert.deepEqual(Object.keys(rows), manifest.stages.map((item) => item.stage));
    assert.deepEqual(rows.data, ['step done', '✓', 'done', '100%',
        `CPU · ${shown('11:00')}-${shown('11:05')} · 5 min (expected ~5 min) · CPU 85% · GPU 3% - The data stage`]);
    assert.deepEqual(rows['context-network'], ['step running', '●', '50% (2 of 4) · 50 min left', '50%',
        `CPU · ${shown('11:10')}-now · 50 min (expected ~60 min) · CPU 35% · GPU 98% - The context-network stage`]);
    assert.deepEqual(rows['voice-a'], ['step running', '●', '50% · 4 min left', '50%',
        `GPU · ${shown('11:10')}-now · 50 min (expected ~40 min) · CPU 35% · GPU 98% - The voice-a stage`]);
    assert.deepEqual(rows['voice-b'], ['step waiting', '○', 'waiting', '0%',
        `GPU · expected ~30 min · forecast ${shown('12:03')}-${shown('12:33')} - The voice-b stage`]);
    assert.deepEqual(groupRows(), {
        'Data': ['phase done', '100% of ~5 min', '100%', 'complete', '1 of 1 stages done'],
        'G2P': ['phase running', '48% of ~65 min', '47.7%', '● context-network · 50% (2 of 4) · 50 min left', '1 of 3 stages done'],
        'Voice': ['phase running', '29% of ~76 min', '28.9%', '● voice-a · 50% · 4 min left', '1 of 4 stages done'],
        'Package': ['phase waiting', '0% of ~60 s', '0%', '', '0 of 1 stages done'],
        'Samples': ['phase waiting', '0% of ~2 min', '0%', '', '0 of 2 stages done']
    });

    // The training runs - the unwritten last line of voice A's log isn't its last step, and the recipe's stop is its target
    assert.deepEqual(cards(), [
        ['true', 'voice-a', 'live', '50%', 'step 100 / 200', '2.00 s/step · 3 min left', 'train total 3.000 · val 5.000',
            'updated 1 s ago', `${count(61234)} parameters`],
        ['false', 'voice-b', 'waiting', '0%', 'not started - the voice-b stage is waiting']
    ]);
});


test('dashboard, stage progress', async () => {
    // Making the training speech - the stages' first-run minutes, and the progress of its log's phases: 100 of 400 clips
    // in 10 minutes, 30 minutes left
    await begin(() => {
        serve('build/train/stages.jsonl', eventLines(['train', '11:50'], ['data', 'start', '11:50']));
        serve('build/train/logs/data.log', 'generate: 400 clips\n  100/400 clips, 600 s\n');
    });
    assert.deepEqual(stageRows().data.slice(0, 4), ['step running', '●', '25% (generate 100 of 400) · 30 min left', '25%']);
    assert.match(stageRows().data[4], /10 min \(expected ~65 min\)/);

    // No finished part - the time so far of the expected time; and no log - past the expected time
    await begin(() => {
        serve('build/train/stages.jsonl', eventLines(['train', '11:30'], ...span('data', '11:30', '11:45'),
            ['context-network', 'start', '11:45'], ['heteronyms', 'start', '11:45']));
        serve('build/train/context/train.log', 'step 5\n');
    });
    let rows = stageRows();
    assert.deepEqual(rows['context-network'].slice(2, 4), ['25% (0 of 4) · 45 min left', '25%']);
    assert.deepEqual(rows.heteronyms.slice(2, 4), ['over its expected time', '99%']);

    // Within its expected time, and its progress's log not written yet
    await begin(() => {
        serve('build/train/stages.jsonl', eventLines(['train', '11:30'], ...span('data', '11:30', '11:45'),
            ['context-network', 'start', '11:45']));
        files.delete('build/train/context/train.log');
    });
    assert.deepEqual(stageRows()['context-network'].slice(2, 4), ['25% · 45 min left', '25%']);

    // A voice stage waiting for the GPU
    await begin(() => serve('build/train/logs/voice-a.log', 'gpulock: waiting for the GPU\n'));
    rows = stageRows();
    assert.deepEqual(rows['voice-a'].slice(0, 4), ['step queued', '◌', 'queued for the GPU', '0%']);
    assert.equal(groupRows().Voice[3], '◌ voice-a · queued for the GPU');
});


test('dashboard, stages marked done', async () => {
    // A stage with a stamp and no events is done as of its stamp
    await begin(() => {
        serve('build/train/stages.jsonl', '');
        serve('build/train/data.done', '', at('11:20'));
    });
    assert.deepEqual(stageRows().data, ['step done', '✓', 'done', '100%',
        `CPU · ${shown('11:20')}-${shown('11:20')} · 0 s (expected ~5 min) - The data stage`]);
    assert.equal(stageRows().g2p[0], 'step waiting');

    // An end without a start's time
    await begin(() => serve('build/train/stages.jsonl', lines(
        {'stage': 'heteronyms', 'event': 'fail', 'time': at('11:10') / 1000, 'status': 1},
        {'stage': 'heteronyms', 'event': 'end', 'time': at('11:20') / 1000}
    )));
    assert.equal(stageRows().heteronyms[4], `CPU · done ${shown('11:20')} - The heteronyms stage`);
});


test('dashboard, a failed make train', async () => {
    await begin(() => {
        serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ...span('data', '11:00', '11:05'),
            ['heteronyms', 'start', '11:05'], ['heteronyms', 'fail', '11:10', {'status': 2}],
            ['g2p', 'start', '11:05'], ['g2p', 'fail', '11:12', {'signal': 'terminated'}]));
        serve('build/train/util.log', utilLines(['11:00', 90, 0, 50, '-', '-', '-'], ['11:20', 10, 0, 50, '-', '-', '-']), at('11:20'));
        serve('build/train/logs/heteronyms.log', 'Traceback\n', at('11:10'));
    });
    assert.equal(byId('trainFacts').textContent.startsWith(
        `failed · started ${shown('11:00')} (20 min) · last activity ${shown('11:20')} · `), true);
    assert.equal(byId('tabFactTrain').textContent, 'failed');
    assert.deepEqual(stageRows().heteronyms, ['step failed', '✕', 'failed', '100%',
        `CPU · ${shown('11:05')}-${shown('11:10')} · 5 min (expected ~60 s) · exit status 2 - The heteronyms stage`]);
    assert.match(stageRows().g2p[4], /terminated - The g2p stage$/);
    assert.deepEqual(gateRows().slice(0, 2), [
        ['step failed', '✕', 'failed', 'the stage failed'], ['step failed', '✕', 'failed', 'the stage failed']
    ]);
    // (the failed stage's band is red)
    const canvas = byId('utilChart');
    assert.deepEqual(drawn(canvas, 'fillStyle').filter(([color]) => color === '#b91c1c').length, 2);
});


test('dashboard, a stopped make train', async () => {
    // Its sampler stopped at 11:32, and so make did - the end is its last activity
    await begin(() => files.set('build/train/util.log', {...files.get('build/train/util.log'), 'modified': at('11:32')}));
    assert.equal(byId('trainFacts').textContent,
        `stopped · started ${shown('11:00')} (32 min) · last activity ${shown('11:32')} · 54 min of work left · build/train`);
    assert.deepEqual(stageRows()['context-network'].slice(0, 3), ['step stopped', '■', 'stopped 50% (2 of 4)']);
    assert.match(stageRows()['context-network'][4], / · 22 min \(expected ~60 min\)/);
});


test('dashboard, a finished make train', async () => {
    const evaluated = {'panel': {'wer': 5.126, 'gap': 1234.4, 'plain': 'clear'}, 'parameters': 61234,
        'size': {'moduleBytes': 409600, 'moduleGzipBytes': 307200}};
    const finish = () => {
        serve('build/train/stages.jsonl', eventLines(['train', '11:00'],
            ...manifest.stages.flatMap(({'stage': name}) => span(name, '11:00', '11:50'))));
        serve('build/train/logs/g2p.log', 'check: build/train/g2pModel.js differs - within the tolerances\n');
        serve('build/train/logs/context-network.log', '5 folds: 98.1%\n');
        serve('build/train/eval/baseline/result.json', evaluated);
        serve('build/train/eval/voice/result.json', {'panel': {}});
        serve('build/train/eval/summary.json', {'name': 'voice', 'passed': true,
            'rows': [{'name': 'voice', 'within': {'wer': true, 'gap': false}}], 'tolerance': {'wer': 0.5, 'gap': 0.02, 'steady': 3}});
    };
    await begin(finish);
    assert.equal(byId('trainFacts').textContent,
        `finished · started ${shown('11:00')} (50 min) · finished ${shown('11:50')} · build/train`);
    assert.equal(byId('trainBar').style.width, '100%');
    assert.equal(byId('tabFactTrain').textContent, 'finished');
    assert.deepEqual(gateRows(), [
        ['step done', '✓', 'passed', 'check: the 12 relabeled words are the committed ones'],
        ['step done', '✓', 'passed', 'check: build/train/g2pModel.js differs - within the tolerances · held-out context: 5 folds: 98.1%'],
        ['step done', '✓', 'scored', `WER 5.13% · gap 1234 · clear · ${count(61234)} parameters · module 400 KB (300 KB gzip)`],
        ['step done', '✓', 'scored', 'WER -% · gap - · - parameters · module 0 KB (0 KB gzip)'],
        ['step done', '✓', 'passed', 'wer ✓ · gap ✕ · tolerance: WER +0.5, gap +2%, steady 3']
    ]);
    const canvas = byId('utilChart');
    // (the chart ends at the run's end, without the line at now)
    assert.equal(labels(canvas).at(-1), shown('11:50'));
    assert.deepEqual(drawn(canvas, 'setLineDash'), [[[3, 3]], [[]]]);
    assert.equal(nowLines(canvas).length, 0);

    // The gate failed, of a summary without its details; and an evaluation being written
    await begin(() => {
        finish();
        serve('build/train/logs/heteronyms.log', 'check: the 12 relabeled words differ - FAILED\n');
        serve('build/train/eval/baseline/result.json', '{"panel"');
        serve('build/train/eval/voice/result.json', {});
        serve('build/train/eval/summary.json', {'passed': false});
    });
    assert.deepEqual([gateRows()[0], gateRows()[2], gateRows()[4]], [
        ['step failed', '✕', 'failed', 'check: the 12 relabeled words differ - FAILED'],
        ['step waiting', '○', 'waiting', 'when the baseline-eval stage is done (done)'],
        ['step failed', '✕', 'failed', ' · ']
    ]);
});


test('dashboard, make train-g2p', async () => {
    // The stages that aren't its target's are skipped
    await begin(() => {
        serve('build/train/stages.jsonl', eventLines(['train-g2p', '11:50'], ['data', 'start', '11:50']));
        serve('build/train/eval/summary.json', '');
    });
    assert.equal(byId('trainTitle').firstChild.nodeValue, 'make train-g2p');
    assert.deepEqual(stageRows()['voice-a'],
        ['step skipped', '–', 'not in this run', '0%', 'GPU · not in this run\'s make target - The voice-a stage']);
    assert.deepEqual(groupRows().Voice, ['phase skipped', 'not in this run', '0%', '', '4 stages, none in this run\'s make target']);
    assert.deepEqual(gateRows()[2], ['step waiting', '○', 'not in this run', 'when the baseline-eval stage is done (skipped)']);
    assert.deepEqual(texts(byId('trainSamples'), '.empty'), ['This make train run renders no listening samples.']);

    // A group with a skipped stage - and a gate's stage running
    await begin(() => {
        serve('train/data/train-stages.json', {...manifest, 'targets': {...manifest.targets, 'train-g2p': ['heteronyms']}});
        serve('build/train/stages.jsonl', eventLines(['train-g2p', '11:50'], ...span('data', '11:50', '11:55'),
            ['heteronyms', 'start', '12:00']));
        serve('build/train/logs/heteronyms.log', 'reading\n');
    });
    assert.deepEqual(groupRows().G2P.at(-1), '0 of 1 stages done (2 not in this run)');
    assert.deepEqual(gateRows()[0], ['step running', '●', 'waiting', 'when the heteronyms stage is done (running)']);
});


test('dashboard, no make train', async () => {
    // No record of a run - and no recipe
    await begin(() => {
        files.clear();
        serve('train/data/train-stages.json', manifest);
    });
    assert.equal(byId('trainFacts').textContent, 'no make train record in build/train/ - start make train, or open the dashboard with ' +
        `?train=DIR · ETA ${shown('13:22')} (82 min left) · build/train`);
    assert.equal(byId('trainBar').style.width, '0%');
    assert.equal(byId('utilFacts').textContent,
        'no samples yet - make\'s utilization sampler (tools/trainutil.sh) writes TRAIN_DIR/util.log');
    assert.deepEqual(cards().map((card) => card.slice(1, 3)), [['voice-a', 'waiting'], ['voice-b', 'waiting']]);

    // The sampler started, and no stage yet
    await begin(() => {
        serve('build/train/stages.jsonl', '');
        serve('build/train/util.log', utilLines(['11:59', 5, 0, 50, 60, 70, 0]));
    });
    assert.equal(byId('trainFacts').textContent.startsWith(`waiting · ETA ${shown('13:22')}`), true);
    assert.equal(byId('utilFacts').textContent.startsWith('now CPU 5% · GPU 0%'), true);

    // No stage manifest
    await begin(() => files.clear());
    assert.equal(byId('trainFacts').textContent, 'no stage manifest (train/data/train-stages.json)');
    assert.equal(byId('trainSamplesSection').hidden, true);
    assert.equal(byId('tabFactListen').textContent, '');
    assert.deepEqual(texts(byId('logs'), '.empty'), ['No logs yet.']);

    // The manifest being written - the page stays as it was
    await begin(() => serve('train/data/train-stages.json', '{"stages": ['));
    assert.equal(byId('trainFacts').textContent, 'no stage manifest (train/data/train-stages.json)');

    // Another directory's run
    dom.reconfigure({'url': 'http://localhost:8000/tools/dashboard/?train=../other/build/train/#train'});
    await begin(() => serve('../other/build/train/stages.jsonl', ''));
    assert.match(byId('trainFacts').textContent, / · \.\.\/other\/build\/train$/);
    dom.reconfigure({'url': 'http://localhost:8000/tools/dashboard/#train'});
});


test('dashboard, the utilization', async () => {
    await begin();

    // Charging - and the GPU idle, and the Mac throttled, by the samples' intervals (the gap from 11:02 to 11:30 isn't
    // counted)
    assert.equal(byId('utilFacts').textContent, 'now CPU 30% · GPU 100% · memory 61% · system 60 W (in 70 W - charging the battery) · ' +
        'thermal pressure nominal (28 min ago) · run mean CPU 60% · GPU 50% · GPU idle 2 min of 4 min sampled · ' +
        'throttled (thermal pressure moderate or higher - the GPU stages about 50% slower) 2 min');

    // The chart - 104 to 390 is 11:00 to the ETA, 12:54, and 8 to 128 is 100% to 0%
    const canvas = byId('utilChart');
    const plotX = (minutes) => 104 + 286 * minutes / 114;
    const near = (actual, expected) => {
        assert.equal(actual.length, expected.length, JSON.stringify(actual));
        actual.flat().forEach((value, index) => assert.ok(Math.abs(value - expected.flat()[index]) < 0.001, JSON.stringify(actual)));
    };
    assert.deepEqual([canvas.width, canvas.height, canvas.style.height], [400, 303, '303px']);
    const shading = canvas.drawing.slice(canvas.drawing.findIndex(([name, value]) => name === 'fillStyle' && value === '#b4530933'));
    near([shading[1].slice(1)], [[plotX(0), 8, 286 * 2 / 114, 120]]);
    const cpu = canvas.drawing.slice(canvas.drawing.findIndex(([name, value]) => name === 'strokeStyle' && value === '#15803d'));
    assert.deepEqual(cpu.slice(3, 7).map(([name]) => name), ['moveTo', 'lineTo', 'moveTo', 'lineTo']);
    near(cpu.slice(3, 7).map((call) => call.slice(1)), [[plotX(0), 20], [plotX(2), 32], [plotX(30), 80], [plotX(32), 92]]);
    near(nowLines(canvas).map((call) => call.slice(1)), [[plotX(60), 8], [plotX(60), 281]]);
    assert.deepEqual(labels(canvas), ['0%', '50%', '100%', ...manifest.stages.map((item) => item.stage),
        shown('11:30'), shown('11:45'), shown('12:00'), shown('12:15'), shown('12:30'), shown('11:00'), shown('12:54')]);

    // The data's band, and voice A's so far and its forecast (faded)
    const bands = (name) => {
        const from = canvas.drawing.findIndex((call) => call[0] === 'fillText' && call[1] === name) + 1;
        const to = canvas.drawing.findIndex((call, index) => index > from && ['fillText', 'strokeStyle'].includes(call[0]));
        return canvas.drawing.slice(from, to).filter(([call]) => call !== 'fillText');
    };
    assert.deepEqual(bands('data')[0], ['fillStyle', '#15803d']);
    near([bands('data')[1].slice(1)], [[plotX(0), 140, 286 * 5 / 114, 9]]);
    assert.deepEqual([bands('voice-a')[0][1], bands('voice-a')[2][1]], ['#2563a8', '#2563a844']);
    near([bands('voice-a')[1].slice(1)], [[plotX(10), 205, 286 * 50 / 114, 9]]);
    near([bands('voice-a')[3].slice(1, 2)], [[plotX(60)]]);

    // It's redrawn every 10 seconds
    let {drawing} = canvas;
    await refresh();
    assert.equal(canvas.drawing, drawing);
    await refresh('12:01');
    assert.notEqual(canvas.drawing, drawing);

    // Draining, an unknown thermal pressure; neither; and nothing but the CPU and the GPU sampled
    const facts = async (...sample) => {
        await begin(() => serve('build/train/util.log', utilLines(['11:58', ...sample])));
        return byId('utilFacts').textContent.split(' (2 min ago)')[0];
    };
    assert.equal(await facts(10, 20, 50, 80, 60, 9), 'now CPU 10% · GPU 20% · memory 50% · ' +
        'system 80 W (in 60 W - draining the battery) · thermal pressure 9');
    assert.equal(await facts(10, 20, 50, 62, 60, 0), 'now CPU 10% · GPU 20% · memory 50% · ' +
        'system 62 W (in 60 W) · thermal pressure nominal');
    assert.equal(await facts(10, 20, '-', '-', '-', '-'), 'now CPU 10% · GPU 20%');

    // A longer run's time axis - every 8 hours of 60
    await begin(() => serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ['g2p', 'start', '11:00'],
        ...span('data', '11:00', '11:05')).replaceAll(String(at('11:00') / 1000), String(at('11:00') / 1000 - 60 * 3600))));
    ({drawing} = canvas);
    const ticks = labels(canvas).slice(3 + manifest.stages.length, -2);
    assert.equal(new Set(ticks).size, 3);
    assert.deepEqual(ticks.slice(3), ticks.slice(0, -3));

    // Without a window's pixel ratio, it's 1; with a phone's, the canvas is larger
    window.devicePixelRatio = 3;
    window.dispatchEvent(new window.Event('resize'));
    assert.notEqual(canvas.drawing, drawing);
    assert.deepEqual([canvas.width, drawn(canvas, 'scale')], [1200, [[3, 3]]]);
    window.devicePixelRatio = undefined;
    window.dispatchEvent(new window.Event('resize'));
    assert.equal(canvas.width, 400);
});


test('dashboard, the curves', async () => {
    await begin();
    const chart = (title) => [...byId('trainCharts').children].find((element) => (
        element.querySelector('h3').firstChild.nodeValue === title
    ));
    assert.equal(byId('trainChartsTitle').textContent, 'Curves - voice-a');
    assert.deepEqual([...byId('trainCharts').children].map((element) => element.querySelector('h3').firstChild.nodeValue), [
        'Loss (total)', 'Spectral loss', 'Durations', 'Pitch error (val, cents)', 'Seconds per step (stalls show as spikes)',
        'Learning rate', 'critic'
    ]);

    // The total loss, on a log scale - train smoothed (4, and 0.8 * 4 + 0.2 * 3), and one validation
    const total = chart('Loss (total)');
    assert.deepEqual(texts(total, '.legend span'), ['train (smoothed)', 'val']);
    assert.equal(total.querySelector('.legend span').style.getPropertyValue('--swatch'), '#2563a8');
    let canvas = total.querySelector('canvas');
    assert.deepEqual([labels(canvas)[0], ...labels(canvas).slice(4)], ['3.80', '5.00', 'step 50', '100']);
    const series = canvas.drawing.slice(canvas.drawing.findIndex(([name, value]) => name === 'strokeStyle' && value === '#2563a8'));
    const [, , , [, seriesX, seriesY]] = series;
    assert.equal(seriesX, 48);
    assert.ok(Math.abs(seriesY - (8 + (1 - Math.log10(4 / 3.8) / Math.log10(5 / 3.8)) * 170)) < 0.001);
    assert.deepEqual(series[4].slice(1), [390, 178]);
    assert.equal(drawn(canvas, 'arc').length, 2);

    // A constant's range, over 100 to a whole number, and too few points
    canvas = chart('Learning rate').querySelector('canvas');
    assert.deepEqual([labels(canvas)[0], labels(canvas)[4]], ['-0.499', '0.501']);
    assert.deepEqual(labels(chart('Pitch error (val, cents)').querySelector('canvas')), ['Not enough data yet']);

    // A measurement without an explanation - and a pitch error's labels
    await begin(() => serve('build/train/runs/voice-a/log.jsonl', lines(
        {'val': {'step': 50, 'f0Cents': 200, 'novel': 1}}, {'val': {'step': 100, 'f0Cents': 100, 'novel': 2}},
        {'other': {'step': 1}}, {'note': 'x'}
    )));
    canvas = chart('Pitch error (val, cents)').querySelector('canvas');
    assert.deepEqual(labels(canvas).slice(0, 5), ['100', '125', '150', '175', '200']);
    assert.equal(chart('novel').querySelector('.help'), null);
    assert.deepEqual(cards()[0].slice(2), ['live', '0%', 'step 0 / 200', '- s/step · - left', 'train total - · val -', 'updated 1 s ago',
        `${count(61234)} parameters`]);

    // Its explanation, shown and hidden - and kept across refreshes
    const help = () => chart('Spectral loss').querySelector('.help');
    const shownHelp = () => [help().querySelector('.help-text').hidden, help().querySelector('button').getAttribute('aria-expanded')];
    assert.deepEqual(shownHelp(), [true, 'false']);
    help().querySelector('button').click();
    assert.deepEqual(shownHelp(), [false, 'true']);
    await begin();
    assert.deepEqual(shownHelp(), [false, 'true']);
    help().querySelector('button').click();
    assert.deepEqual(shownHelp(), [true, 'false']);

    // Unchanged, they aren't drawn again
    canvas = chart('Loss (total)').querySelector('canvas');
    await refresh();
    assert.equal(chart('Loss (total)').querySelector('canvas'), canvas);

    // Another run - not started, so without curves
    document.querySelectorAll('#trainRuns .run')[1].click();
    assert.deepEqual(cards().map((card) => card[0]), ['false', 'true']);
    assert.equal(localStorage.getItem('training-dashboard-train-run-v1'), 'voice-b');
    assert.equal(byId('trainChartsTitle').textContent, 'Curves');
    assert.deepEqual(texts(byId('trainCharts'), '.empty'), ['Select a run.']);
    document.querySelector('#trainRuns .run').click();

    // A refresh keeps the cards - the focused one keeps the keyboard's focus, its facts current
    const [card] = document.querySelectorAll('#trainRuns .run');
    card.focus();
    const facts = card.querySelector('.facts').textContent;
    await refresh('12:01');
    assert.equal(document.querySelector('#trainRuns .run'), card);
    assert.equal(document.activeElement, card);
    assert.notEqual(card.querySelector('.facts').textContent, facts);
});


test('dashboard, the training runs', async () => {
    // Voice A finished (its stop reached); voice B failed, in its latest launch, without a recipe
    const steps = (step) => lines(
        {'train': {'step': step, 'total': 1, 'secondsPerStep': 1}}, {'val': {'step': step, 'spectral': 0.25, 'total': 9}}
    );
    const voiceB = (log) => () => {
        serve('train/data/train.json', {'voice': {'a': recipe.voice.a}});
        serve('build/train/runs/voice-a/log.jsonl', steps(200));
        serve('build/train/runs/voice-b/log.jsonl', steps(10));
        serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ...span('data', '11:00', '11:05'),
            ...span('voice-a', '11:05', '11:30'), ['voice-b', 'start', '11:30']));
        serve('build/train/logs/voice-b.log', log);
    };
    await begin(voiceB('50 steps from 0\nValueError: first\n80 steps from 5\nTraceback (most recent call last)\nValueError: NaN loss\n'));
    assert.deepEqual(cards()[0].slice(1, 7), [
        'voice-a', 'finished', '100%', 'step 200 / 200', '1.00 s/step · -', 'train total 1.000 · val 0.250'
    ]);
    assert.deepEqual(cards()[1].slice(1), [
        'voice-b', 'failed', '12.5%', 'step 10 / 80', '1.00 s/step · -', 'train total 1.000 · val 0.250',
        'updated 1 s ago', 'ValueError: NaN loss'
    ]);

    // An error of an earlier launch isn't its state; and its log without a target
    await begin(voiceB('50 steps from 0\nValueError: first\n80 steps from 5\n'));
    assert.deepEqual(cards()[1].slice(2, 6), ['live', '12.5%', 'step 10 / 80', '1.00 s/step · 70 s left']);
    await begin(voiceB('starting\n'));
    assert.deepEqual(cards()[1].slice(2, 6), ['live', '0%', 'step 10', '1.00 s/step · - left']);

    // Quiet for minutes, and for long - and a run with steps and no text log
    await begin(() => {
        serve('build/train/runs/voice-a/log.jsonl', steps(100), at('11:50'));
        serve('build/train/logs/voice-a.log', '15000 steps from 0\n', at('11:50'));
        serve('build/train/runs/voice-b/log.jsonl', steps(1), at('11:10'));
    });
    assert.deepEqual(cards().map((card) => card[2]), ['stalled', 'stopped']);
    assert.match(cards()[1].at(-1), /^updated 50 min ago$/);

    // One without validations, of a stage without a recipe
    const renamed = (first, second) => ({...manifest, 'firstRun': undefined, 'stages': manifest.stages.map(({recipe: _path, ...item}) => (
        item.run ? {...item, 'run': {'voice-a': first, 'voice-b': second}[item.run]} : item
    ))});
    await begin(() => {
        serve('train/data/train-stages.json', renamed('one', 'two'));
        serve('build/train/runs/two/log.jsonl', lines({'train': {'step': 1, 'total': 1}}));
    });
    assert.deepEqual(cards()[0].slice(1, 5), ['one', 'live', '0%', `step 0 / ${count(15000)}`]);
    assert.equal(cards()[1][6], 'train total 1.000');
    assert.equal(byId('trainChartsTitle').textContent, 'Curves - one');

    // The run shown when the selected one isn't the manifest's - the live one (one, above), else the last started, else
    // the first, else none
    const selected = async (names, started) => {
        await begin(() => {
            serve('train/data/train-stages.json', renamed(...names));
            files.delete('build/train/logs/voice-a.log');
            started.forEach((name) => serve(`build/train/runs/${name}/log.jsonl`, steps(1), at('11:00')));
        });
        return cards().find((card) => card[0] === 'true')[1];
    };
    assert.equal(await selected(['three', 'four'], ['three', 'four']), 'four');
    assert.equal(await selected(['five', 'six'], ['five']), 'five');
    assert.equal(await selected(['seven', 'eight'], []), 'seven');

    // A manifest without training runs - and the remembered groups unreadable
    localStorage.setItem('training-dashboard-train-groups-v1', '{');
    await begin(() => serve('train/data/train-stages.json', {...manifest, 'stages': manifest.stages.map(({run: _run, ...item}) => item)}));
    assert.deepEqual(cards(), []);
    assert.equal(byId('trainChartsTitle').textContent, 'Curves');
    assert.deepEqual([...document.querySelectorAll('#trainStages .phase')].map((group) => group.open), [true, true, true, true, true]);
});


test('dashboard, the logs', async () => {
    // The most recently updated first, each one's last 14 lines - the expanded one's last 500
    const numbered = (total) => Array.from({'length': total}, (_value, index) => `line ${index + 1}`);
    const names = () => texts(byId('logs'), 'h3 > span').map((text) => text.replace(/^make train: (?:logs\/)?/, ''));
    const pre = (name) => [...document.querySelectorAll('#logs .log')].find((log) => log.textContent.includes(name)).querySelector('pre');
    await begin(() => {
        serve('build/train/logs/data.log', `${numbered(600).join('\n')}\n`, at('11:58'));
        serve('build/train/logs/voice-a.log', `${numbered(20).join('\r')}\n\n`, at('11:59'));
    });
    assert.deepEqual(names(), [
        'context-network.log · updated 1 s ago', 'util.log · updated 1 s ago', 'voice-a.log · updated 60 s ago',
        'data.log · updated 2 min ago', 'baseline-eval.log · updated 53 min ago', 'heteronyms.log · updated 54 min ago'
    ]);
    assert.equal(pre('voice-a').textContent, numbered(20).slice(-14).join('\n'));
    assert.equal(pre('data').textContent, numbered(600).slice(-500).join('\n'));
    assert.deepEqual([byId('activeCount').textContent, byId('olderCount').textContent, byId('tabFactLogs').textContent],
        ['(4)', '(0 more)', '4 active']);

    // Each scrolled to its end; one scrolled up stays there when it changes
    serve('build/train/logs/voice-a.log', 'line 21\n');
    await refresh();
    assert.deepEqual([pre('voice-a').scrollTop, pre('data').scrollTop], [1000, 1000]);
    pre('voice-a').scrollTop = 300;
    serve('build/train/logs/voice-a.log', 'line 21\nline 22\n');
    await refresh();
    assert.equal(pre('voice-a').textContent, 'line 21\nline 22');
    assert.deepEqual([pre('voice-a').scrollTop, pre('data').scrollTop], [300, 1000]);

    // Unchanged, only their ages change
    const kept = pre('voice-a');
    await refresh('12:02');
    assert.equal(pre('voice-a'), kept);
    assert.equal(names().includes('voice-a.log · updated 2 min ago'), true);

    // Collapsed and expanded - remembered
    const expand = (name) => pre(name).parentElement.querySelector('button');
    assert.deepEqual([expand('data').textContent, expand('data').title], ['Collapse', 'Show the last 14 lines']);
    expand('data').click();
    assert.deepEqual([expand('data').textContent, pre('data').textContent], ['Expand', numbered(600).slice(-14).join('\n')]);
    assert.equal(localStorage.getItem('training-dashboard-expanded-logs-v1'), '[]');
    expand('voice-a').click();
    assert.equal(pre('voice-a').parentElement.className, 'log expanded');
    assert.equal(localStorage.getItem('training-dashboard-expanded-logs-v1'), '["make train: logs/voice-a.log"]');

    // Active only
    const toggle = (id, checked) => {
        byId(id).checked = checked;
        byId(id).dispatchEvent(new window.Event('change'));
    };
    await refresh('12:01');
    toggle('activeLogs', true);
    assert.equal(names().length, 3);
    assert.equal(byId('olderLogs').disabled, true);
    assert.equal(localStorage.getItem('training-dashboard-active-logs-v1'), 'true');
    await refresh('12:30');
    assert.deepEqual(texts(byId('logs'), '.empty'), ['No active logs - none updated in the last 3 minutes.']);
    assert.equal(byId('tabFactLogs').textContent, '');
    toggle('activeLogs', false);
    assert.equal(names().length, 6);

    // More than 12 - the older ones shown when asked for
    await begin(() => {
        const more = Array.from({'length': 9}, (_value, index) => stage(`extra-${index}`, 'Data', 'cpu', 1, []));
        serve('train/data/train-stages.json', {...manifest, 'stages': [...manifest.stages, ...more]});
        serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ...[...manifest.stages.slice(0, 5), ...more].flatMap(
            ({'stage': name}) => span(name, '11:00', '11:10')
        )));
        more.forEach((item) => serve(`build/train/logs/${item.stage}.log`, 'extra\n', at('11:10')));
    });
    assert.deepEqual([names().length, byId('olderCount').textContent], [12, '(2 more)']);
    toggle('olderLogs', true);
    assert.equal(names().length, 14);
    assert.equal(localStorage.getItem('training-dashboard-older-logs-v1'), 'true');
    toggle('olderLogs', false);
    assert.equal(names().length, 12);
});


test('dashboard, the listening samples', async () => {
    const samplesIndex = (...stages) => stages.flatMap((name) => [['female', 'Female'], ['male', 'Male']].map(([speaker, label]) => ({
        'stage': name, speaker, label, 'sex': speaker, 'text': 'ishmael', 'file': `${name} ${speaker}.wav`, 'model': 'voiceModel.js',
        'step': name === 'reference' ? null : 10000
    })));
    const blocks = () => [...byId('trainSamples').children].map((block) => texts(block, 'h3, .facts'));
    const trainedNote = 'stage B\'s model as the gate scored it - make train packages it if it passes';
    const shippedNote = 'lib/models/voiceModel.js';

    // Waiting, by the stages' states
    await begin();
    assert.deepEqual(blocks(), [
        ['The trained voice', `${trainedNote} · waiting - rendered when the voice-eval stage finishes`],
        ['The shipped model', `${shippedNote} · waiting - rendered when the voices' data stage finishes`]
    ]);
    assert.equal(byId('trainSamplesFacts').textContent, '0 of 2 rendered · build/train/samples/');
    await begin(() => serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ['samples-reference', 'start', '11:59'],
        ['samples-voice-b', 'start', '11:58'], ['samples-voice-b', 'fail', '11:59', {'status': 1}])));
    assert.deepEqual(blocks().map((block) => block[1].split(' · ')[1]), ['failed - see logs/samples-voice-b.log', 'rendering...']);
    await begin(() => serve('build/train/stages.jsonl', eventLines(['train', '11:00'], ...span('samples-reference', '11:58', '11:59'))));
    assert.equal(blocks()[1][1], `${shippedNote} · done`);

    // The shipped model's rendered - each speaker's player, by text
    const run = (...stages) => () => serve('build/train/samples/index.json', samplesIndex(...stages));
    await begin(run('reference'));
    assert.deepEqual(blocks()[1], ['The shipped model', `${shippedNote} · voiceModel.js`]);
    assert.deepEqual(texts(byId('trainSamples'), '.sample-text > *'), ['Moby-Dick', 'Call me Ishmael.']);
    assert.deepEqual(texts(byId('trainSamples'), '.voice-head span'), ['Female', 'female', 'Male', 'male']);
    assert.deepEqual(texts(byId('trainSamples'), '.voice-take'), ['shipped', 'shipped']);
    const audio = byId('trainSamples').querySelector('audio');
    assert.equal(audio.src, `${root}build/train/samples/reference%20female.wav`);
    assert.deepEqual([byId('tabFactListen').textContent, byId('tabDotListen').hidden], ['', true]);

    // The trained voice's, too - each beside the shipped model's, the shipped model's players kept, and the tab's dot
    await begin(run('reference', 'voice-b'));
    assert.deepEqual(blocks()[0], ['The trained voice', `${trainedNote} · voiceModel.js · step ${count(10000)}`]);
    assert.deepEqual(texts(byId('trainSamples').children[0], '.voice-take'), ['new', 'shipped', 'new', 'shipped']);
    assert.deepEqual([...byId('trainSamples').children[0].querySelectorAll('audio')].map((item) => item.src.split('/').at(-1)),
        ['voice-b%20female.wav', 'reference%20female.wav', 'voice-b%20male.wav', 'reference%20male.wav']);
    assert.equal(byId('trainSamples').children[1].querySelector('audio'), audio);
    assert.equal(byId('trainSamplesFacts').textContent, '2 of 2 rendered · build/train/samples/');
    assert.deepEqual([byId('tabFactListen').textContent, byId('tabDotListen').hidden], ['the trained voice', false]);

    // Listened to - no dot, and none for the same samples later
    byId('tab-listen').click();
    assert.equal(byId('tabDotListen').hidden, true);
    assert.equal(localStorage.getItem('training-dashboard-heard-v1'), `${root}build/train/samples/ voice-b`);
    await begin(() => serve('build/train/samples/index.json', '['));
    assert.equal(blocks()[0][1], `${trainedNote} · voiceModel.js · step ${count(10000)}`);
    await begin(run('voice-b'));
    assert.deepEqual(texts(byId('trainSamples').children[0], '.voice-take'), ['new', 'new']);
    assert.equal(byId('tabDotListen').hidden, true);
    byId('tab-train').click();
    await begin(run('reference', 'voice-b'));
    assert.equal(byId('tabDotListen').hidden, true);

    // Samples of a model and a text the page has no names for - and no recipe
    const samplesStage = stage('samples-a', 'Samples', 'cpu', 1, [], {'samples': 'voice-a'});
    const samplesManifest = {...manifest, 'stages': [...manifest.stages.slice(0, -2), samplesStage], 'targets': {'train': ['samples-a']}};
    await begin(() => {
        files.delete('train/data/train.json');
        serve('train/data/train-stages.json', samplesManifest);
        serve('build/train/samples/index.json', samplesIndex('voice-a'));
    });
    assert.deepEqual(blocks(), [['voice-a', `voiceModel.js · step ${count(10000)}`]]);
    assert.deepEqual(texts(byId('trainSamples'), '.sample-text > *'), ['ishmael', '']);
    assert.equal(byId('tabFactListen').textContent, 'voice-a');
    await begin(() => serve('train/data/train-stages.json', samplesManifest));
    assert.deepEqual(blocks(), [['voice-a', ' · waiting - rendered when the voice-eval stage finishes']]);
});


test('dashboard, the files fetched', async () => {
    const sent = (path) => requests.filter(([requested]) => requested === path).map(([, options]) => options);
    const data = 'build/train/logs/data.log';
    await begin();

    // An unchanged file that settled - asked for if it's changed since, and quiet for 5 minutes, every 10 seconds
    requests = [];
    await refresh();
    assert.deepEqual([sent(data).length, sent('build/train/util.log').length], [0, 1]);
    assert.deepEqual(sent('build/train/util.log')[0], {'cache': 'no-store', 'headers': {}});
    await refresh('12:01');
    const since = (clock) => ({'cache': 'no-store', 'headers': {'If-Modified-Since': new Date(at(clock)).toUTCString()}});
    assert.deepEqual(sent(data), [since('11:05')]);
    assert.match(stageRows().data[1], /✓/);

    // A server that's gone - what it last served stays; back, a removed file is gone
    offline = true;
    await refresh('12:02');
    assert.equal(byId('trainFacts').textContent.startsWith('stopped'), true);
    assert.equal(texts(byId('logs'), 'h3').length, 6);
    offline = false;
    files.delete(data);
    await refresh('12:03');
    assert.equal(texts(byId('logs'), 'h3').length, 5);

    // A server without Last-Modified - read again each time, as changed now
    files.set(data, {'text': 'data\n', 'modified': null});
    await refresh('12:20');
    requests = [];
    await refresh();
    assert.deepEqual(sent(data), [{'cache': 'no-store', 'headers': {}}]);
    assert.equal(texts(byId('logs'), 'h3 > span')[0], 'make train: logs/data.log · updated 0 s ago');
});


test('dashboard, its own files changed', async () => {
    const [checkCode, ms] = interval;
    assert.equal(ms, 5000);
    const code = ['tools/dashboard/index.html', 'tools/dashboard/dashboard.js', 'tools/dashboard/train.js'];
    const serveCode = (...clocks) => clocks.forEach((clock, index) => serve(code[index], '', clock === null ? null : at(clock)));
    await begin();
    requests = [];
    await checkCode();
    assert.deepEqual(requests, code.map((path) => [path, {'method': 'HEAD', 'cache': 'no-store'}]));

    // The page's versions; the same; one changed, and unsettled - changed again, back, then missing, then unknown
    const versions = [
        ['10:00', '10:00', '10:00'], ['10:00', '10:00', '10:00'], ['10:00', '10:01', '10:00'], ['10:00', '10:02', '10:00'],
        ['10:00', '10:00', '10:00'], ['10:00', '10:02', '10:00'], ['10:00', '10:02'], ['10:00', '10:02', '10:00'], ['10:00', '10:02', null]
    ];
    for (const clocks of versions) {
        code.forEach((path) => files.delete(path));
        serveCode(...clocks);
        await checkCode();
    }
    offline = true;
    await checkCode();
    offline = false;
    assert.deepEqual(errors, []);

    // The same change twice in a row reloads the page (which jsdom doesn't do)
    serveCode('10:00', '10:02', '10:00');
    await checkCode();
    assert.deepEqual(errors, []);
    await checkCode();
    assert.equal(errors.length, 1);
    assert.match(errors[0], /navigation/);
});


test('dashboard, the tabs', async () => {
    const state = () => ['train', 'listen', 'logs'].map((name) => [
        byId(`tab-${name}`).getAttribute('aria-selected'), byId(`tab-${name}`).tabIndex, byId(`panel-${name}`).hidden
    ]);
    const off = ['false', -1, true];
    const on = ['true', 0, false];
    await begin();
    byId('tab-logs').click();
    assert.deepEqual(state(), [off, off, on]);
    assert.equal(window.location.hash, '#logs');
    assert.equal(localStorage.getItem('training-dashboard-tab-v1'), 'logs');

    // The arrow keys, around; another key does nothing
    const press = (key) => document.activeElement.dispatchEvent(new window.KeyboardEvent('keydown', {key}));
    byId('tab-logs').focus();
    press('ArrowRight');
    assert.deepEqual([state(), document.activeElement.id], [[on, off, off], 'tab-train']);
    press('ArrowLeft');
    assert.equal(document.activeElement.id, 'tab-logs');
    press('Enter');
    assert.deepEqual(state(), [off, off, on]);

    // The utilization isn't drawn on another tab
    const {drawing} = byId('utilChart');
    await refresh('12:01');
    assert.equal(byId('utilChart').drawing, drawing);

    // The URL's hash - an unknown one is the Train tab
    const setHash = (hash) => {
        window.history.replaceState(null, '', hash);
        window.dispatchEvent(new window.Event('hashchange'));
    };
    setHash('#listen');
    assert.deepEqual(state(), [off, on, off]);
    setHash('#unknown');
    assert.deepEqual([state(), window.location.hash], [[on, off, off], '#unknown']);

    // A group of stages closed - remembered
    const group = document.querySelector('#trainStages .phase');
    group.open = false;
    group.dispatchEvent(new window.Event('toggle'));
    assert.equal(JSON.parse(localStorage.getItem('training-dashboard-train-groups-v1')).Data, false);

    // Without storage, the page works the same
    const unavailable = () => {
        throw new Error('unavailable');
    };
    setGlobals({'localStorage': {'getItem': unavailable, 'setItem': unavailable}});
    byId('tab-logs').click();
    assert.deepEqual(state(), [off, off, on]);
    await begin(() => serve('train/data/train-stages.json', {...manifest, 'description': 'changed'}));
    assert.equal(byId('trainFacts').textContent.startsWith('running'), true);
    assert.equal(document.querySelector('#trainStages .phase').open, true);
});
