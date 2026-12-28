// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {createServer} from 'node:http';
import {main} from '../tools/perf/send.js';
import {runTool} from './toolHelpers.js';
import test from 'node:test';


// A stand-in for the lab's backend - {port, commands (posted), paths (requested)}, its clients and its responses for the
// command's result in turn
async function startBackend(context, {clients = ['phone'], results = []}) {
    const backend = {'commands': [], 'paths': []};
    const server = createServer(async (request, response) => {
        const chunks = [];
        for await (const chunk of request) {
            chunks.push(chunk);
        }
        backend.paths.push(`${request.method} ${request.url}`);
        if (request.method === 'POST') {
            backend.commands.push(JSON.parse(Buffer.concat(chunks).toString('utf8')));
        }
        response.end(JSON.stringify(request.method === 'POST' ? {'id': 7, clients} : results.shift()));
    });
    await new Promise((resolve) => {
        server.listen(0, 'localhost', resolve);
    });
    context.after(() => server.close());
    backend.port = String(server.address().port);
    return backend;
}


// Send a command - its exit status, and the lines printed
async function send(context, args) {
    const lines = {};
    const mocks = ['log', 'error'].map((name) => context.mock.method(console, name, (line) => {
        lines[name] = line;
    }));
    const status = await main(args);
    mocks.forEach((mock) => mock.mock.restore());
    return {status, ...lines};
}


test('send', async (context) => {
    // A command's options, for every client - its result, once it isn't pending
    const result = {'client': 'phone', 'command': 7, 'result': {'runs': []}};
    const backend = await startBackend(context, {'results': [{'pending': true}, result]});
    assert.deepEqual(await send(context, ['timing', '{"lib": "lib"}', '--port', backend.port]),
        {'status': 0, 'log': JSON.stringify(result)});
    assert.deepEqual(backend.commands, [{'lib': 'lib', 'type': 'timing'}]);
    assert.deepEqual(backend.paths, ['POST /api/command', 'GET /api/result?id=7', 'GET /api/result?id=7']);
});


test('send, client', async (context) => {
    // A command for a client that hasn't polled yet, and its error
    const backend = await startBackend(context, {'clients': [], 'results': [{'error': 'failed'}]});
    assert.deepEqual(await send(context, ['--client', 'tablet', '--port', backend.port, 'info']),
        {'status': 1, 'log': '{"error":"failed"}'});
    assert.deepEqual(backend.commands, [{'type': 'info', 'client': 'tablet'}]);
});


test('send, no result', async (context) => {
    // No clients, and no result in time
    const none = await startBackend(context, {'clients': []});
    assert.deepEqual(await send(context, ['info', '--port', none.port]),
        {'status': 1, 'error': 'no clients have polled - open the lab on the phone first'});
    const late = await startBackend(context, {});
    assert.deepEqual(await send(context, ['info', '--port', late.port, '--timeout', '0']),
        {'status': 1, 'error': 'no result for command 7 in 0 s'});
});


test('send, command line', async (context) => {
    const backend = await startBackend(context, {'results': [{'error': 'failed'}]});
    assert.deepEqual(await runTool('tools/perf/send.js', ['info', '--port', backend.port]),
        {'status': 1, 'stdout': '{"error":"failed"}\n', 'stderr': ''});
});
