// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The voice lab's page (tools/voicelab/voicelab.js), with the package's lib/ and models - one page, started again with
// each store

import {afterEach, mock, test} from 'node:test';
import {modelLoader, textBlocks} from '../lib/synthesis.js';
import {openPage, setGlobals, settle, until} from './pageHelpers.js';
import {NAMES} from '../lib/params.js';
import {strict as assert} from 'node:assert';
import {concatBlocks} from '../lib/render.js';
import {registerHooks} from 'node:module';


// The lab staged (make voicelab) - lib/ beside it as picovox/lib/, and the trained voice (the shipped one here) - and its
// modules that fail to load
const imports = [];
const failing = new Set();
registerHooks({'resolve': (specifier, context, next) => {
    imports.push(specifier);
    if (failing.has(specifier)) {
        throw new Error(`cannot load ${specifier}`);
    }
    const staged = specifier.replace(/^\.\/picovox\/lib\//, '../../lib/').replace(/^\.\/trained\//, '../../lib/models/');
    return next(staged, context);
}});


// The page
const {window} = openPage('tools/voicelab/index.html', 'http://localhost:8770/', ['document', 'Option']);
const {document} = window;
const byId = (id) => document.getElementById(id);
const texts = (root, selector) => [...root.querySelectorAll(selector)].map((element) => element.textContent);
const status = () => [byId('status').textContent, byId('status').className];


// The audio - its nodes made and connected, and the sources played
const played = [];
class FakeNode {
    constructor(kind) {
        this.kind = kind;
        this.outputs = [];
        this.gain = {'value': 1};
        this.stops = 0;
    }

    connect(node) {
        this.outputs.push(node);
        return node;
    }

    start() {
        played.push(this);
    }

    stop() {
        this.stops += 1;
    }
}
let resumes = 0;
function createBuffer(channels, length, sampleRate) {
    const data = Array.from({'length': channels}, () => new Float32Array(length));
    return {
        sampleRate, data, 'getChannelData': (channel) => data[channel], 'copyToChannel': (samples, channel) => data[channel].set(samples)
    };
}
setGlobals({'AudioContext': class {
    constructor() {
        Object.assign(this, {
            'state': 'suspended', 'sampleRate': 8000, 'destination': new FakeNode('destination'), createBuffer,
            'createBufferSource': () => new FakeNode('source'), 'createGain': () => new FakeNode('gain'),
            'createConvolver': () => new FakeNode('convolver')
        });
    }

    resume() {
        resumes += 1;
        this.state = 'running';
        return Promise.resolve();
    }
}});


// The server - path -> JSON answered (a function's result, called with the request's body), or a status; else it can't be
// reached
const served = new Map();
const posts = [];
setGlobals({'fetch': async (path, {method = 'GET', body = null} = {}) => {
    if (method === 'POST') {
        posts.push([path, body === null ? null : JSON.parse(body)]);
    }
    if (!served.has(path)) {
        throw new TypeError('fetch failed');
    }
    const answer = await served.get(path);
    return typeof answer === 'number' ? new Response('', {'status': answer}) : new Response(JSON.stringify(answer));
}});


// Click a play button - the source it plays, when it's rendered
async function playOf(button) {
    const count = played.length;
    button.click();
    await until(() => played.length > count);
    return played.at(-1);
}


// The package's voice model (and its G2P)
const model = await modelLoader(() => import('../lib/models/g2pModel.js'), () => import('../lib/models/voiceModel.js'))();


// Whether two sample arrays are the same
const sameSamples = (actual, expected) => actual.length === expected.length && actual.every((value, index) => value === expected[index]);


// The buttons are clicked in the page's order, shuffled by a fixed random
mock.method(Math, 'random', () => 0);
afterEach(() => posts.splice(0));


// Start the page - no store, PicoVox failing to load (its first import)
failing.add('./picovox/lib/models/g2pModel.js');
const {editFrames, start} = await import('../tools/voicelab/voicelab.js');
await until(() => status()[0] !== 'Loading PicoVox…');
const started = status();
failing.clear();


test('editFrames', () => {
    const [f0, b1, b2, ah] = ['f0', 'b1', 'b2', 'ah'].map((name) => NAMES.indexOf(name));
    const frames = [100, 110, 150].map((value) => {
        const frame = new Float64Array(NAMES.length).fill(1);
        frame[f0] = value;
        frame[NAMES.indexOf('b3')] = value;
        return frame;
    });
    const column = (settings, index) => editFrames(frames, settings).map((frame) => frame[index]);

    // Unchanged - copies; and each kind of edit, only its parameters
    assert.deepEqual(editFrames(frames, {'jitter': 1, 'sampleRate': 44100}), frames);
    assert.notEqual(editFrames(frames, {})[0], frames[0]);
    assert.deepEqual(column({'bandwidth': 2}, b1), [2, 2, 2]);
    assert.deepEqual(column({'b1Scale': 0.5}, b1), [0.5, 0.5, 0.5]);
    assert.deepEqual(column({'b1Scale': 0.5}, b2), [1, 1, 1]);
    assert.deepEqual(column({'ah': -12}, ah), [-11, -11, -11]);
    assert.deepEqual(column({'b3Floor': 110}, NAMES.indexOf('b3')), [110, 110, 150]);
    // (10 ms - the frame before and the frame after, those there are)
    assert.deepEqual(column({'smoothF0': 10}, f0), [105, 120, 130]);
    assert.deepEqual(frames.map((frame) => frame[f0]), [100, 110, 150]);
});


test('voicelab, no PicoVox', () => {
    assert.deepEqual(started, ['PicoVox failed to load: cannot load ./picovox/lib/models/g2pModel.js', 'status warn']);
    assert.equal(byId('explore-model').hidden, true);
});


test('voicelab, no store', async () => {
    // Connecting, then without one
    const {promise, 'resolve': answer} = Promise.withResolvers();
    served.set('./api/questions', promise);
    served.set('./trained/voiceModel.js', 404);
    const starting = start();
    await until(() => status()[0].startsWith('PicoVox ready'));
    assert.deepEqual(status(), ['PicoVox ready - connecting to the notes store…', 'status ']);
    answer(404);
    await starting;
    assert.deepEqual(status(), [
        'Ready to explore - answers can\'t be saved in this view (open the published page signed in to claude.ai).', 'status warn'
    ]);
    assert.deepEqual(texts(byId('explore-model'), 'option'), ['Shipped models']);
    assert.equal(byId('question').textContent, 'Waiting for Claude\'s questions…');

    // Nothing to save the settings to
    byId('preset-name').value = 'Mine';
    byId('preset-save').click();
    await settle();
    assert.equal(byId('preset-name').value, 'Mine');
});


test('voicelab, the tabs', () => {
    const state = () => ['questions', 'explore'].map(
        (name) => [byId(`tab-${name}`).getAttribute('aria-selected'), byId(`view-${name}`).hidden]
    );
    byId('tab-explore').click();
    assert.deepEqual(state(), [['false', true], ['true', false]]);
    byId('tab-questions').click();
    assert.deepEqual(state(), [['true', false], ['false', true]]);
});


test('voicelab, explore', async () => {
    assert.deepEqual(texts(byId('explore-voice'), 'option').slice(0, 2), ['Male (male)', 'Female (female)']);
    assert.equal(byId('explore-voice').value, 'female');
    assert.equal(texts(byId('explore-text'), 'option')[1], 'It was the best of times, it was the worst of times, it w…');
    const slide = (key, value) => {
        byId(`slider-${key}`).value = String(value);
        byId(`slider-${key}`).dispatchEvent(new window.Event('input'));
        return byId(`slider-${key}`).nextElementSibling.textContent;
    };
    assert.deepEqual([slide('jitter', 2.5), slide('ah', 3), slide('ah', -3), slide('roomMix', 0.3), slide('sampleRate', 44100)],
        ['2.5×', '+3 dB', '-3 dB', '30%', '44100 Hz']);
    assert.deepEqual([byId('slider-roomSize').min, byId('slider-roomSize').max, byId('slider-roomSize').value], ['0.2', '1.6', '0.6']);

    // The baseline is the package's own speech, dry - whatever the sliders
    byId('explore-text').value = '1';
    const text = 'It was the best of times, it was the worst of times, it was the age of wisdom.';
    const button = byId('explore-baseline');
    const baseline = await playOf(button);
    assert.equal(baseline.buffer.sampleRate, 24000);
    assert.equal(sameSamples(baseline.buffer.data[0], concatBlocks([...textBlocks(model, text, {'voice': 'female', 'seed': 1000})])), true);
    assert.deepEqual(baseline.outputs.map((node) => [node.kind, node.gain.value, node.outputs[0].kind]), [['gain', 1, 'destination']]);
    assert.deepEqual([resumes, button.textContent, button.disabled, button.className], [1, 'Play baseline', false, 'btn play playing']);

    // With the sliders' settings - another rate and sound, in a room; it stops the baseline
    const room = await playOf(byId('explore-play'));
    assert.equal(room.buffer.sampleRate, 44100);
    assert.ok(Math.abs(room.buffer.data[0].length / 44100 - baseline.buffer.data[0].length / 24000) < 0.1);
    assert.equal(baseline.stops, 1);
    assert.equal(button.className, 'btn play');
    const [dry, convolver] = room.outputs;
    assert.deepEqual([dry.gain.value, convolver.kind, convolver.normalize, convolver.outputs[0].gain.value],
        [Math.sqrt(1 - 0.3 * 0.3), 'convolver', false, 0.3]);

    // The room - silent for 8 ms, then decaying noise of unit energy, 0.6 seconds, each side its own
    const [left, right] = convolver.buffer.data;
    assert.equal(left.length, 0.608 * 8000);
    assert.equal(left.subarray(0, 64).every((value) => value === 0), true);
    const energy = (samples) => samples.reduce((sum, value) => sum + value * value, 0);
    assert.ok(Math.abs(energy(left) - 1) < 1e-5 && Math.abs(energy(right) - 1) < 1e-5);
    assert.ok(energy(left.subarray(64, 1000)) > 0.8 && energy(left.subarray(4000)) < 1e-4);
    assert.equal(sameSamples(left, right), false);

    // An earlier source's end isn't the playing one's; the playing one's is. The same settings aren't rendered again.
    baseline.onended();
    assert.equal(byId('explore-play').className, 'btn play primary playing');
    room.onended();
    assert.equal(byId('explore-play').className, 'btn play primary');
    const again = await playOf(byId('explore-play'));
    assert.deepEqual([room.stops, again.outputs[1].buffer === convolver.buffer], [0, true]);
    again.onended();

    // Another play asked for while one renders - only it plays
    slide('sampleRate', 24000);
    const count = played.length;
    byId('explore-play').click();
    assert.deepEqual([byId('explore-play').disabled, byId('explore-play').textContent], [true, 'Rendering…']);
    await playOf(button);
    await until(() => !byId('explore-play').disabled);
    await settle();
    assert.equal(played.length, count + 1);
    assert.equal(sameSamples(played.at(-1).buffer.data[0], baseline.buffer.data[0]), true);

    // Reset
    byId('explore-reset').click();
    assert.deepEqual([byId('slider-jitter').value, byId('slider-jitter').nextElementSibling.textContent], ['1', '1×']);
});


// An artifact's db store - each collection's listener {next, error}, the documents set, and the presets added
function fakeStore() {
    const store = {'listeners': {}, 'orders': [], 'sets': [], 'added': [], 'error': null};
    const save = async (list, item) => {
        await settle();
        if (store.error !== null) {
            throw store.error;
        }
        list.push(item);
    };
    const collection = (name) => ({
        'orderBy': (...order) => {
            store.orders.push([name, ...order]);
            return collection(name);
        },
        'onSnapshot': (next, error) => {
            store.listeners[name] = {next, error};
        },
        'add': (item) => save(store.added, item)
    });
    store.db = {collection, 'doc': (path) => ({'set': (body) => save(store.sets, [path, body])})};
    store.show = (name, items) => store.listeners[name].next({
        'empty': items.length === 0, 'docs': items.map(({id, ...data}) => ({id, 'data': () => data}))
    });
    return store;
}


// The question shown - {progress, prompt, text, hint, players, choices}, and its buttons
const shownQuestion = () => ({
    'progress': byId('question').querySelector('.progress').textContent, 'prompt': byId('question').querySelector('.prompt').textContent,
    'text': byId('question').querySelector('.text').textContent, 'hint': byId('question').querySelector('.hint').textContent,
    'players': texts(byId('question'), '.play'), 'choices': texts(byId('question'), '[aria-pressed]')
});
const buttonOf = (text) => [...byId('question').querySelectorAll('button')].find((button) => button.textContent === text);
const store = fakeStore();


test('voicelab, Claude\'s questions', async () => {
    served.set('./trained/voiceModel.js', {});
    setGlobals({'claude': {'use': (name) => {
        assert.equal(name, 'db');
        return Promise.resolve(store.db);
    }}});
    await start();
    assert.deepEqual(status(), ['Ready.', 'status ok']);
    assert.deepEqual(texts(byId('explore-model'), 'option'), ['Shipped models', 'Trained voice (make train)']);
    assert.equal(byId('explore-model').hidden, false);
    assert.deepEqual(store.orders, [['questions', 'order'], ['presets', 'savedAt', 'desc']]);

    // One answered, one retired - the first of the rest, its versions shuffled (B is the first)
    store.show('answers', [{'id': 'q0', 'choice': 'Same', 'answeredAt': '2026-10-16T10:00:00Z'}]);
    assert.equal(byId('question').textContent, 'Waiting for Claude\'s questions…');
    const versions = [{'name': 'one', 'settings': {'shelf': -6}}, {'voice': 'female', 'model': 'trained'}];
    const questions = [
        {'id': 'q0', 'type': 'ab', 'prompt': 'Zero?', 'text': 'Hi.', 'versions': versions},
        {'id': 'old', 'type': 'ab', 'prompt': 'Old?', 'text': 'Hi.', 'versions': versions, 'retired': true},
        {'id': 'q1', 'type': 'ab', 'prompt': 'Which is clearer?', 'text': 'Hi.', 'voice': 'male', versions},
        {'id': 'q2', 'type': 'yesno', 'prompt': 'Buzzing?', 'text': 'Ho.', 'voice': 'male', 'versions': [{}]},
        {'id': 'q3', 'type': 'choice', 'prompt': 'What is it?', 'text': 'Hi. Ho.\n\nHi.', 'voice': 'male', 'hint': 'Pick one.',
            'versions': [{'settings': {'roomMix': 0.2}}], 'options': ['Breathy', 'Dull']},
        {'id': 'q4', 'type': 'ab', 'prompt': 'Better?', 'text': 'Hi.', 'voice': 'male', 'model': 'trained', 'allowSame': false,
            'shuffle': false, versions}
    ];
    store.show('questions', questions);
    assert.deepEqual(shownQuestion(), {'progress': 'Question 2 of 5', 'prompt': 'Which is clearer?', 'text': '"Hi."',
        'hint': 'Play each as often as you like, then choose.', 'players': ['Play A', 'Play B'], 'choices': ['A', 'B', 'Same']});

    // A version's own voice and model, else the question's, else the shipped
    const note = byId('note-q1');
    const trained = await playOf(buttonOf('Play A'));
    assert.equal(imports.includes('./trained/voiceModel.js'), true);
    await playOf(buttonOf('Play A'));
    const shelf = await playOf(buttonOf('Play B'));
    assert.equal(sameSamples(trained.buffer.data[0], shelf.buffer.data[0]), false);

    // The questions again - the one shown stays as it is
    note.value = 'warmer';
    store.show('questions', questions);
    assert.equal(byId('note-q1'), note);

    // Answered - it's the version's own index and name, and the playing stops; not saved, it can be sent again
    assert.equal(buttonOf('Submit').disabled, true);
    buttonOf('A').click();
    buttonOf('B').click();
    assert.deepEqual([...byId('question').querySelectorAll('[aria-pressed]')].map((button) => button.getAttribute('aria-pressed')),
        ['false', 'true', 'false']);
    store.error = Object.assign(new Error('read-only'), {'code': 'invalid_argument'});
    buttonOf('Submit').click();
    assert.equal(buttonOf('Submit').disabled, true);
    assert.equal(shelf.stops, 1);
    await until(() => !buttonOf('Submit').disabled);
    assert.deepEqual(status(), ['You can\'t answer on this page (read-only).', 'status warn']);
    store.error = new Error('offline');
    buttonOf('Submit').click();
    await until(() => !buttonOf('Submit').disabled);
    assert.deepEqual(status(), ['Not saved - the store is unavailable. Try again in a moment.', 'status warn']);
    store.error = null;
    const answer = async () => {
        const count = store.sets.length;
        const question = shownQuestion().prompt;
        buttonOf('Submit').click();
        await until(() => store.sets.length > count && byId('question').querySelector('.prompt')?.textContent !== question);
        assert.deepEqual(status(), ['Answer saved.', 'status ok']);
        const [path, {answeredAt, ...body}] = store.sets.at(-1);
        assert.ok(Math.abs(Date.now() - Date.parse(answeredAt)) < 60000);
        return [path, body];
    };
    assert.deepEqual(await answer(), ['answers/q1', {'question': 'q1', 'choice': 'B', 'versionIndex': 0, 'version': 'one', 'order': [1, 0],
        'plays': {'A': 2, 'B': 1}, 'note': 'warmer'}]);

    // Yes or no - a version without settings is the shipped model's
    assert.deepEqual(shownQuestion(), {'progress': 'Question 3 of 5', 'prompt': 'Buzzing?', 'text': '"Ho."', 'hint': 'Answer yes or no.',
        'players': ['Play'], 'choices': ['Yes', 'No']});
    const shipped = await playOf(buttonOf('Play'));
    assert.equal(sameSamples(shipped.buffer.data[0], concatBlocks([...textBlocks(model, 'Ho.', {'voice': 'male', 'seed': 1000})])), true);
    buttonOf('Yes').click();
    assert.deepEqual((await answer())[1], {'question': 'q2', 'choice': 'Yes', 'versionIndex': null, 'version': null, 'order': [0],
        'plays': {'A': 1}, 'note': ''});

    // One of its options - its paragraphs spoken as the package speaks them, in the usual room
    assert.deepEqual([shownQuestion().hint, shownQuestion().choices], ['Pick one.', ['Breathy', 'Dull']]);
    const paragraphs = await playOf(buttonOf('Play'));
    const blocks = [...textBlocks(model, 'Hi. Ho.\n\nHi.', {'voice': 'male', 'seed': 1000})];
    assert.equal(sameSamples(paragraphs.buffer.data[0], concatBlocks(blocks)), true);
    assert.equal(paragraphs.outputs[1].buffer.data[0].length, 0.608 * 8000);
    buttonOf('Dull').click();
    const [, {choice}] = await answer();
    assert.equal(choice, 'Dull');

    // In order, without Same - a version without a name; then they're all answered
    assert.deepEqual(shownQuestion().choices, ['A', 'B']);
    buttonOf('B').click();
    const [, last] = await answer();
    assert.deepEqual([last.order, last.versionIndex, last.version], [[0, 1], 1, null]);
    assert.equal(byId('question').textContent, 'All 5 questions answered - thank you. Tell Claude, and new ones will appear here.');

    // The store gone
    store.listeners.questions.error();
    assert.deepEqual(status(), ['The store stopped responding - reload to reconnect.', 'status warn']);
});


test('voicelab, saved settings', async () => {
    const save = async () => {
        const [before] = status();
        byId('preset-save').click();
        await until(() => status()[0] !== before);
    };
    byId('explore-voice').value = 'male';
    byId('explore-text').value = '2';
    byId('preset-name').value = ' Warm ';
    byId('preset-note').value = 'nice';
    store.error = new Error('offline');
    await save();
    assert.deepEqual([status(), byId('preset-name').value], [['Not saved - the store is unavailable.', 'status warn'], ' Warm ']);
    store.error = null;
    await save();
    assert.deepEqual([status()[0], byId('preset-name').value, byId('preset-note').value], ['Settings saved.', '', '']);
    const [{settings, savedAt, ...preset}] = store.added;
    assert.deepEqual(preset, {'name': 'Warm', 'voice': 'male', 'model': 'shipped', 'textIndex': 2, 'note': 'nice'});
    assert.deepEqual([settings.jitter, settings.ah, settings.sampleRate, savedAt.length], [1, 0, 24000, 24]);

    // Listed, and loaded into Explore
    store.show('presets', [
        {'id': 'p1', 'name': 'Breathy', 'voice': 'sarah', 'model': 'trained', 'textIndex': 3, 'note': 'airy',
            'settings': {'ah': 6, 'roomMix': 0.2, 'jitter': 1}},
        {'id': 'p2', 'name': '', 'voice': 'james', 'model': 'removed'}
    ]);
    assert.deepEqual([...document.querySelectorAll('.preset')].map((row) => texts(row, 'span')), [
        ['Breathy', 'sarah (trained): Aspiration (breath) +6 dB, Stereo room (mix) 20% - airy'], ['(unnamed)', 'james: baseline']
    ]);
    const explored = () => [byId('explore-voice').value, byId('explore-model').value, byId('explore-text').value, byId('slider-ah').value];
    const [first, second] = document.querySelectorAll('.preset button');
    first.click();
    assert.deepEqual(explored(), ['sarah', 'trained', '3', '6']);
    second.click();
    assert.deepEqual(explored(), ['james', 'shipped', '0', '0']);
    store.show('presets', []);
    assert.equal(byId('presets').textContent, 'None yet.');
});


test('voicelab, make train-check\'s A/B', async () => {
    // Its server's questions, in rounds, and the answers so far - five of them Same
    const trial = (id, round) => ({id, round, 'type': 'ab', 'prompt': 'Which?', 'text': 'Hi.', 'voice': 'male',
        'versions': [{'name': 'shipped', 'model': 'shipped'}, {'name': 'trained', 'model': 'trained'}]});
    const same = Object.fromEntries([1, 2, 3, 4, 5].map((index) => [
        `one ${index}`, {'choice': 'Same', 'answeredAt': `2026-10-16T10:0${index}:00Z`}
    ]));
    served.set('./api/questions', [...Object.keys(same).map((id) => trial(id, 1)), trial('two 1', 2), trial('two 2', 2)]);
    served.set('./api/answers', same);
    await start();
    assert.equal(shownQuestion().progress, 'Question 1 of 2 (round 2)');
    assert.equal(byId('presets').textContent, 'None yet.');
    assert.equal(buttonOf('Finish - I can\'t hear a difference'), undefined);

    // Saved to the server; the sixth Same in a row offers to finish
    served.set('./api/answers/two%201', 500);
    buttonOf('Same').click();
    buttonOf('Submit').click();
    await until(() => !buttonOf('Submit').disabled);
    assert.equal(status()[0], 'Not saved - the store is unavailable. Try again in a moment.');
    served.set('./api/answers/two%201', {});
    buttonOf('Submit').click();
    await until(() => status()[0] === 'Answer saved.');
    assert.deepEqual([posts.at(-1)[0], posts.at(-1)[1].choice, posts.at(-1)[1].version], ['./api/answers/two%201', 'Same', null]);
    assert.equal(shownQuestion().progress, 'Question 2 of 2 (round 2)');

    // Finished - or not, when the server's gone
    const finish = buttonOf('Finish - I can\'t hear a difference');
    finish.click();
    assert.equal(finish.disabled, true);
    await until(() => !finish.disabled);
    assert.deepEqual(status(), ['Not finished - the A/B server is unavailable.', 'status warn']);
    served.set('./api/finish', {});
    finish.click();
    await until(() => byId('question').querySelector('button') === null);
    assert.equal(byId('question').textContent, 'Finished - no audible difference. The report is in your terminal.');

    // It keeps no settings
    byId('preset-save').click();
    await until(() => status()[0] === 'Not saved - the store is unavailable.');

    // Started again with every trial answered
    served.set('./api/answers', {...same, 'two 1': same['one 1'], 'two 2': same['one 1']});
    await start();
    assert.equal(byId('question').textContent, 'All 7 questions answered - thank you. The report is in your terminal.');
});


test('voicelab, a voice that fails to load', async () => {
    // (a voice the models don't have)
    byId('explore-voice').append(new window.Option('Nobody', 'nobody'));
    byId('explore-voice').value = 'nobody';
    const count = played.length;
    byId('explore-play').click();
    await until(() => !byId('explore-play').disabled);
    assert.match(status()[0], /^Couldn't synthesize: /);
    assert.deepEqual([status()[1], byId('explore-play').textContent, played.length], ['status warn', 'Play', count]);
});
