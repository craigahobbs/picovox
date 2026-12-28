// The performance lab's backend - serves the repository (the front end, tools/perf/index.html, imports the package's
// lib/ - or a variant of it, build/perf/variants/<name>/lib/ - straight from it) to a phone on the local network, queues
// commands for the front ends, which poll for them, and records their results in build/perf/results.jsonl.
//
//     node tools/perf/server.js [--port 8090] [--root DIR]  # then open the printed URL on the phone (DIR: serve another
//                                                          # app - PicoShelf, say - instead of the repository)
//     node tools/perf/send.js timing '{"lib": "lib"}'     # queue a command and print its result (tools/perf/send.js)
//
// The API (JSON):
// - GET /api/next?client=ID - the client's next command (waits up to 20 s - long polling), else {'type': 'none'}
// - POST /api/result - a client's result ({client, command, ...}), appended to build/perf/results.jsonl
// - POST /api/command - queue a command ({type, ...} - for every client, or {client} for one) - returns its id
// - GET /api/result?id=N - the result of command N (waits up to 20 s), else {'pending': true}
// - GET /api/clients - the clients and when each last polled
// - POST /log - an app's log (PicoShelf's ?timing&log=URL timeline), appended to build/perf/devlog.jsonl

import {appendFileSync, mkdirSync} from 'node:fs';
import {contentTypes, sendFile} from '../serve.js';
import {dirname, join, resolve} from 'node:path';
import {Buffer} from 'node:buffer';
import {createServer} from 'node:http';
import {fileURLToPath} from 'node:url';
import {networkInterfaces} from 'node:os';
import process from 'node:process';


// The repository, and the server's settings - the directory served, the results' directory, the long poll's wait (ms), and
// the address (every one) and port listened on
const repository = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const settings = {'root': repository, 'results': join(repository, 'build/perf'), 'waitMs': 20000, 'host': '0.0.0.0', 'port': 8090};


// The queue - commands by id, each client's pending command ids, the clients' last polls, the results by command id, and
// the waiters (long polls) for a client's command or a command's result
const commands = new Map();
const pending = new Map();
const clients = new Map();
const results = new Map();
const commandWaiters = new Map();
const resultWaiters = new Map();
let nextId = 1;


// Read a request's JSON body
function readJson(request) {
    return new Promise((resolveBody, reject) => {
        const chunks = [];
        request.on('data', (chunk) => chunks.push(chunk));
        request.on('end', () => {
            try {
                resolveBody(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'));
            } catch (error) {
                reject(error);
            }
        });
        request.on('error', reject);
    });
}


// Send a JSON response
function sendJson(response, value, status = 200) {
    response.writeHead(status, {'Content-Type': contentTypes['.json'], 'Cache-Control': 'no-store'});
    response.end(JSON.stringify(value));
}


// Queue a command for one client or every known client - its id
function queueCommand(command) {
    const id = nextId++;
    const entry = {...command, id};
    commands.set(id, entry);
    const targets = command.client ? [command.client] : [...clients.keys()];
    for (const client of targets) {
        if (!pending.has(client)) {
            pending.set(client, []);
        }
        pending.get(client).push(id);
        const waiter = commandWaiters.get(client);
        if (waiter) {
            commandWaiters.delete(client);
            waiter();
        }
    }
    return id;
}


// A client's next command, or null
function takeCommand(client) {
    const id = pending.get(client).shift();
    return id === undefined ? null : commands.get(id);
}


// Wait (up to the settings' waitMs) for a value - check() is tried now and whenever wake is called, null meaning not yet.
// The latest wait for a key is the one that's woken (a page that's reloaded polls again) - an earlier one times out.
function waitFor(waiters, key, check) {
    return new Promise((resolveValue) => {
        const now = check();
        if (now !== null) {
            resolveValue(now);
            return;
        }
        const wake = () => {
            clearTimeout(timer);
            resolveValue(check());
        };
        const timer = setTimeout(() => {
            if (waiters.get(key) === wake) {
                waiters.delete(key);
            }
            resolveValue(null);
        }, settings.waitMs);
        waiters.set(key, wake);
    });
}


// Append a JSON line to a file in the results' directory
function appendLine(name, value) {
    mkdirSync(settings.results, {'recursive': true});
    appendFileSync(join(settings.results, name), `${JSON.stringify(value)}\n`);
}


// Record a client's result
function recordResult(result) {
    appendLine('results.jsonl', {...result, 'received': new Date().toISOString()});
    if (result.command !== undefined) {
        results.set(result.command, result);
        const waiter = resultWaiters.get(result.command);
        if (waiter) {
            resultWaiters.delete(result.command);
            waiter();
        }
    }
}


// Handle a request
async function handle(request, response) {
    const url = new URL(request.url, 'http://localhost');
    const client = url.searchParams.get('client');
    if (url.pathname === '/' && settings.root === repository) {
        response.writeHead(302, {'Location': '/tools/perf/index.html'});
        response.end();
    } else if (url.pathname === '/' || url.pathname.endsWith('/')) {
        sendFile(response, settings.root, `${url.pathname}index.html`);
    } else if (url.pathname === '/log' && request.method === 'POST') {
        const body = await new Promise((resolveBody) => {
            const chunks = [];
            request.on('data', (chunk) => chunks.push(chunk));
            request.on('end', () => resolveBody(Buffer.concat(chunks).toString('utf8')));
        });
        appendLine('devlog.jsonl', {'received': new Date().toISOString(), body});
        sendJson(response, {'ok': true});
    } else if (url.pathname === '/api/next' && client) {
        clients.set(client, {'lastPoll': Date.now(), 'agent': request.headers['user-agent'] ?? ''});
        if (!pending.has(client)) {
            pending.set(client, []);
        }
        const command = await waitFor(commandWaiters, client, () => takeCommand(client));
        clients.set(client, {'lastPoll': Date.now(), 'agent': request.headers['user-agent'] ?? ''});
        sendJson(response, command ?? {'type': 'none'});
    } else if (url.pathname === '/api/result' && request.method === 'POST') {
        recordResult(await readJson(request));
        sendJson(response, {'ok': true});
    } else if (url.pathname === '/api/command' && request.method === 'POST') {
        sendJson(response, {'id': queueCommand(await readJson(request)), 'clients': [...clients.keys()]});
    } else if (url.pathname === '/api/result') {
        const id = Number(url.searchParams.get('id'));
        const result = await waitFor(resultWaiters, id, () => results.get(id) ?? null);
        sendJson(response, result ?? {'pending': true});
    } else if (url.pathname === '/api/clients') {
        sendJson(response, Object.fromEntries([...clients].map(([key, value]) => [key, {...value, 'ago': Date.now() - value.lastPoll}])));
    } else {
        sendFile(response, settings.root, url.pathname);
    }
}


// The local network's IPv4 addresses
export function localAddresses(interfaces) {
    return Object.values(interfaces).flat().filter((entry) => entry.family === 'IPv4' && !entry.internal)
        .map((entry) => entry.address);
}


// Main - start the server (options - the settings over the defaults) - returns it
export function main(argv, {stdout = process.stdout, ...options} = {}) {
    Object.assign(settings, options);
    const portIndex = argv.indexOf('--port');
    if (portIndex >= 0) {
        settings.port = Number(argv[portIndex + 1]);
    }
    const rootIndex = argv.indexOf('--root');
    if (rootIndex >= 0) {
        settings.root = resolve(argv[rootIndex + 1]);
    }
    const server = createServer((request, response) => {
        handle(request, response).catch((error) => sendJson(response, {'error': error.message}, 500));
    });
    server.listen(settings.port, settings.host, () => {
        for (const address of localAddresses(networkInterfaces())) {
            stdout.write(`perf lab: http://${address}:${server.address().port}/\n`);
        }
    });
    return server;
}


// The command line
if (import.meta.main) {
    main(process.argv.slice(2));
}
