// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {captureStream, runTool, temporaryDirectory} from './toolHelpers.js';
import {localAddresses, main} from '../tools/perf/server.js';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {strict as assert} from 'node:assert';
import {join} from 'node:path';
import {networkInterfaces} from 'node:os';
import {request} from 'node:http';
import {setTimeout as sleep} from 'node:timers/promises';
import test from 'node:test';


// Start the server on this machine alone, its results in a temporary directory - {port, results, stdout, get(path),
// post(path, body)}, get and post its JSON responses
async function startServer(context, args = [], options = {}) {
    const results = join(temporaryDirectory(context), 'perf');
    const stdout = captureStream();
    const server = main(args, {stdout, results, 'host': '127.0.0.1', 'port': 0, 'waitMs': 10000, ...options});
    await new Promise((resolve) => {
        server.on('listening', resolve);
    });
    context.after(() => {
        server.close();
        server.closeAllConnections();
    });
    const {port} = server.address();
    const url = (path) => `http://127.0.0.1:${port}${path}`;
    const get = async (path) => (await fetch(url(path))).json();
    const post = async (path, body) => (await fetch(url(path), {'method': 'POST', body})).json();
    return {port, results, stdout, url, get, post};
}


// Read a results file's JSON lines - without when each was received
function readLines(path) {
    return readFileSync(path, 'utf8').trimEnd().split('\n').map((line) => {
        const {received, ...value} = JSON.parse(line);
        assert.equal(new Date(received).toISOString(), received);
        return value;
    });
}


test('server.localAddresses', () => {
    assert.deepEqual(localAddresses({
        'lo0': [{'address': '127.0.0.1', 'family': 'IPv4', 'internal': true}],
        'en0': [
            {'address': 'fe80::1', 'family': 'IPv6', 'internal': false}, {'address': '192.168.1.5', 'family': 'IPv4', 'internal': false}
        ],
        'en1': [{'address': '10.0.0.2', 'family': 'IPv4', 'internal': false}]
    }), ['192.168.1.5', '10.0.0.2']);
});


test('server, files', async (context) => {
    // The repository, its page the lab - and the URLs to open
    const {port, stdout, url} = await startServer(context);
    const addresses = localAddresses(networkInterfaces());
    assert.equal(stdout.text, addresses.map((address) => `perf lab: http://${address}:${port}/\n`).join(''));
    const home = await fetch(url('/'), {'redirect': 'manual'});
    assert.deepEqual([home.status, home.headers.get('Location')], [302, '/tools/perf/index.html']);
    const page = await fetch(url('/tools/perf/'));
    assert.deepEqual([page.status, page.headers.get('Content-Type')], [200, 'text/html; charset=utf-8']);
    assert.equal(await page.text(), readFileSync('tools/perf/index.html', 'utf8'));
    assert.equal((await fetch(url('/api/next'))).status, 404);

    // Another app's directory
    const root = temporaryDirectory(context);
    writeFileSync(join(root, 'index.html'), 'the app');
    mkdirSync(join(root, 'sub'));
    writeFileSync(join(root, 'sub', 'index.html'), 'its page');
    const app = await startServer(context, ['--root', root]);
    assert.equal(await (await fetch(app.url('/'))).text(), 'the app');
    assert.equal(await (await fetch(app.url('/sub/'))).text(), 'its page');
});


test('server, commands', async (context) => {
    const {results, get, post} = await startServer(context);

    // A client waits for a command - one for every client - and another client's is queued
    const next = get('/api/next?client=phone');
    let polled = false;
    while (!polled) {
        polled = 'phone' in await get('/api/clients');
    }
    const {id, clients} = await post('/api/command', '{"type": "timing", "lib": "lib"}');
    assert.deepEqual(clients, ['phone']);
    assert.deepEqual(await next, {'type': 'timing', 'lib': 'lib', id});
    const tablet = await post('/api/command', '{"type": "info", "client": "tablet"}');
    assert.deepEqual(tablet, {'id': id + 1, 'clients': ['phone']});
    assert.deepEqual(await get('/api/next?client=tablet'), {'type': 'info', 'client': 'tablet', 'id': id + 1});

    // A command's result - waited for, then there, and recorded with a result of no command
    const waiting = get(`/api/result?id=${id}`);
    await get('/api/clients');
    const result = {'client': 'phone', 'command': id, 'runs': [1]};
    assert.deepEqual(await post('/api/result', JSON.stringify(result)), {'ok': true});
    assert.deepEqual(await waiting, result);
    assert.deepEqual(await get(`/api/result?id=${id}`), result);
    assert.deepEqual(await post('/api/result', '{"client": "phone"}'), {'ok': true});
    assert.deepEqual(readLines(join(results, 'results.jsonl')), [result, {'client': 'phone'}]);

    // An app's log
    assert.deepEqual(await post('/log', 'line one\nline two'), {'ok': true});
    assert.deepEqual(readLines(join(results, 'devlog.jsonl')), [{'body': 'line one\nline two'}]);

    // A command with no body, and one that isn't JSON
    assert.equal((await post('/api/command', '')).id, id + 2);
    assert.match((await post('/api/command', 'not JSON')).error, /not valid JSON/);
});


test('server, waits', async (context) => {
    // No command and no result in time - a client that doesn't say what it is
    const {port, get} = await startServer(context, [], {'waitMs': 20});
    const next = await new Promise((resolve) => {
        request({port, 'host': '127.0.0.1', 'path': '/api/next?client=quiet'}, async (response) => {
            const chunks = [];
            for await (const chunk of response) {
                chunks.push(chunk);
            }
            resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
        }).end();
    });
    assert.deepEqual(next, {'type': 'none'});
    assert.deepEqual(await get('/api/result?id=1000'), {'pending': true});
    const {quiet} = await get('/api/clients');
    assert.equal(quiet.agent, '');
    assert.equal(typeof quiet.lastPoll, 'number');
    assert(quiet.ago >= 0 && quiet.ago < 60000);
});


test('server, a client that polls again', async (context) => {
    // A page that's reloaded polls again - its first poll's timeout doesn't lose its second, which gets the next command
    const {get, post} = await startServer(context, [], {'waitMs': 600});
    const first = get('/api/next?client=reloaded');
    await sleep(300);
    const second = get('/api/next?client=reloaded');
    assert.deepEqual(await first, {'type': 'none'});
    const {id} = await post('/api/command', '{"type": "info", "client": "reloaded"}');
    assert.deepEqual(await second, {'type': 'info', 'client': 'reloaded', id});
});


test('server, command line', async () => {
    // A port that can't be listened on
    const {status, stdout, stderr} = await runTool('tools/perf/server.js', ['--port', '99999']);
    assert.deepEqual([status, stdout], [1, '']);
    assert.match(stderr, /ERR_SOCKET_BAD_PORT/);
});
