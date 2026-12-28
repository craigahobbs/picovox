// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The performance lab's timing worker (tools/perf/labworker.js)

import {setGlobals, until} from './pageHelpers.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// The worker's global scope - a message sent to it, and the message it posts
let post;
setGlobals({'self': {'postMessage': (message) => post(message)}});
await import('../tools/perf/labworker.js');
function send(data) {
    return new Promise((resolve) => {
        post = resolve;
        self.onmessage({data});
    });
}


const lib = new URL('../lib', import.meta.url).href;


test('until', async () => {
    await assert.rejects(until(() => false, 5), {'message': 'timed out waiting for () => false'});
});


test('labworker, a timing', async () => {
    const {type, result} = await send({lib, 'texts': ['Hi.'], 'voices': ['female'], 'passes': 1, 'stages': false});
    assert.equal(type, 'result');
    assert.deepEqual([result.lib, result.passes, result.runs.length], [lib, 1, 1]);
    const [run] = result.runs;
    assert.deepEqual([run.voice, run.text, run.stages], ['female', 0, undefined]);
    assert.ok(run.stream.audio > 0.5 && run.stream.audio < 2);
});


test('labworker, a bench', async () => {
    const {type, result} = await send({'type': 'bench', 'bench': true, 'repeats': 1});
    assert.equal(type, 'result');
    assert.deepEqual([result.speedCheck.length, result.trig.length, result.dot.length], [1, 1, 1]);
});


test('labworker, a timing that fails', async () => {
    const {type, message} = await send({'lib': `${lib}/missing`});
    assert.equal(type, 'error');
    assert.match(message, /^Cannot find module .*\/lib\/missing\/lexicon\.js.* \(.*Error/s);
});
