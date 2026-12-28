// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The development pages' tests' shared helpers - a page's document (jsdom), its scripts as the test imports them

import {JSDOM, VirtualConsole} from 'jsdom';
import {setImmediate, setTimeout} from 'node:timers';
import {readFileSync} from 'node:fs';


// Wait for the page's pending promises
export function settle() {
    return new Promise((resolve) => {
        setImmediate(resolve);
    });
}


// Wait until a condition is true - an error after a timeout (ms)
export async function until(condition, timeout = 10000) {
    const end = performance.now() + timeout;
    while (!condition()) {
        if (performance.now() > end) {
            throw new Error(`timed out waiting for ${condition}`);
        }
        await new Promise((resolve) => {
            setTimeout(resolve, 1);
        });
    }
}


// Define globals for a page's script (navigator is a getter in Node, so they're defined, not assigned)
export function setGlobals(globals) {
    for (const [name, value] of Object.entries(globals)) {
        Object.defineProperty(globalThis, name, {value, 'configurable': true, 'writable': true});
    }
}


// Open a page (its path in the repository) at a URL without running its scripts, its window's names the globals -
// {window, errors} (errors - what jsdom doesn't implement, e.g. a reload's navigation)
export function openPage(path, url, names) {
    const html = readFileSync(new URL(`../${path}`, import.meta.url), 'utf8').replace(/<script[\s\S]*?<\/script>/g, '');
    const errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.on('jsdomError', (error) => errors.push(error.message));
    const dom = new JSDOM(html, {url, virtualConsole});
    setGlobals(Object.fromEntries(names.map((name) => [name, dom.window[name]])));
    return {'window': dom.window, dom, errors};
}
