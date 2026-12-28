// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The performance lab's pipeline workers (tools/perf/labpipe.js) - the network's and the renderer's roles

import {modelLoader, paragraphPause, sentenceFrames, sentencePause, textBlocks} from '../lib/synthesis.js';
import {setGlobals, until} from './pageHelpers.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// The workers' global scope, and the messages they post
const posted = [];
setGlobals({'self': {'postMessage': (message) => posted.push(message)}});
await import('../tools/perf/labpipe.js');


const lib = new URL('../lib', import.meta.url).href;
const model = await modelLoader(() => import('../lib/models/g2pModel.js'), () => import('../lib/models/voiceModel.js'))();
const texts = ['Hi. Ho.', 'Hey.'];


test('labpipe, the network', async () => {
    // What it posts to the renderer - each sentence's channel equalizer, seed, pause, and frames
    const {port1, port2} = new MessageChannel();
    const messages = [];
    port2.onmessage = ({data}) => messages.push(data);
    await self.onmessage({'data': {'role': 'network', lib, 'port': port1, texts}});
    await until(() => messages.at(-1)?.type === 'finish');
    port1.close();
    assert.deepEqual(messages[0], {'type': 'start'});
    const {eq} = sentenceFrames(model, 'Hi.', {'voice': 'male'});
    assert.deepEqual(messages.filter((message) => message.type === 'begin'), [
        {'type': 'begin', eq, 'seed': 1, 'pause': paragraphPause}, {'type': 'begin', eq, 'seed': 2, 'pause': sentencePause},
        {'type': 'begin', eq, 'seed': 1, 'pause': paragraphPause}
    ]);
    assert.equal(messages.filter((message) => message.type === 'end').length, 3);
    const first = messages.slice(0, messages.findIndex((message) => message.type === 'end')).filter((message) => message.type === 'chunk');
    const frames = [...sentenceFrames(model, 'Hi.', {'voice': 'male'}).chunks].flat();
    assert.equal(first.reduce((sum, chunk) => sum + chunk.count, 0), frames.length);
    assert.deepEqual(first.flatMap((chunk) => [...chunk.frames]), frames.flatMap((frame) => [...frame]));

    const [{type, networkMs, loadMs}] = posted.splice(0);
    assert.equal(type, 'done');
    assert.ok(networkMs > 0 && loadMs > 0);
});


test('labpipe, the network and the renderer', async () => {
    const {port1, port2} = new MessageChannel();
    self.onmessage({'data': {'role': 'render', lib, 'port': port2}});
    self.onmessage({'data': {'role': 'network', lib, 'port': port1, texts, 'voice': 'female'}});
    await until(() => posted.length === 2);
    port1.close();

    // The renderer's audio is the texts', whole - its first sound after the network started, before it finished
    const {audio, renderMs, firstMs, wallMs} = posted.find((message) => 'audio' in message);
    const blocks = texts.flatMap((text) => [...textBlocks(model, text, {'voice': 'female'})]);
    const samples = blocks.reduce((sum, block) => sum + block.length, 0);
    assert.ok(Math.abs(audio - samples / 24000) < 1e-9);
    assert.ok(renderMs > 0 && firstMs > 0 && firstMs < wallMs && renderMs <= wallMs);
});
