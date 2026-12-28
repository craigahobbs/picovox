// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {mkdirSync, writeFileSync} from 'node:fs';
import {strict as assert} from 'node:assert';
import {createServer} from 'node:http';
import {join} from 'node:path';
import {sendFile} from '../tools/serve.js';
import {temporaryDirectory} from './toolHelpers.js';
import test from 'node:test';


test('serve.sendFile', async (context) => {
    // A root with files of a known and an unknown type, a directory, and a sibling whose name starts with the root's
    const directory = temporaryDirectory(context);
    const root = join(directory, 'root');
    mkdirSync(join(root, 'sub dir'), {'recursive': true});
    mkdirSync(join(directory, 'root-other'));
    writeFileSync(join(root, 'page.html'), '<p>page</p>');
    writeFileSync(join(root, 'sub dir', 'data.bin'), 'data');
    writeFileSync(join(directory, 'root-other', 'secret.txt'), 'secret');
    const server = createServer((request, response) => sendFile(response, root, request.url));
    await new Promise((resolve) => {
        server.listen(0, '127.0.0.1', resolve);
    });
    context.after(() => server.close());
    const get = async (path) => {
        const response = await fetch(`http://127.0.0.1:${server.address().port}${path}`);
        return [response.status, response.headers.get('Content-Type'), response.headers.get('Cache-Control'), await response.text()];
    };

    // The files - their content types, not cached
    assert.deepEqual(await get('/page.html'), [200, 'text/html; charset=utf-8', 'no-store', '<p>page</p>']);
    assert.deepEqual(await get('/sub%20dir/data.bin'), [200, 'application/octet-stream', 'no-store', 'data']);

    // Not found - a missing file, a directory, the root, a malformed escape, and a file outside the root
    const notFound = [404, 'text/plain', null, 'not found'];
    for (const path of ['/missing.html', '/sub%20dir', '/', '/%zz', '/..%2froot-other/secret.txt']) {
        assert.deepEqual(await get(path), notFound, path);
    }
});
