// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// The development tools' tests' shared helpers - temporary directories, the tools' output captured and their command
// lines run, a small voice model, and a stand-in for lib/

import {mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import process from 'node:process';
import {spawn} from 'node:child_process';
import {tmpdir} from 'node:os';


// The repository
export const repository = fileURLToPath(new URL('..', import.meta.url));


// A test's temporary directory - removed when the test ends
export function temporaryDirectory(context) {
    const directory = realpathSync(mkdtempSync(join(tmpdir(), 'picovox-')));
    context.after(() => rmSync(directory, {'recursive': true, 'force': true}));
    return directory;
}


// A stream that keeps what's written to it (text)
export function captureStream() {
    return {
        'text': '',
        write(text) {
            this.text += text;
        }
    };
}


// Run a tool's command line (its path in the repository) in a new process - {status, stdout, stderr}. options: input
// (standard input), cwd, env (more of the environment), nodeArgs, and onOutput(text, child) - called with the standard
// output so far as it comes.
export function runTool(path, args, {input = '', cwd = repository, env = {}, nodeArgs = [], onOutput = null} = {}) {
    return new Promise((resolve, reject) => {
        const child = spawn(process.execPath, [...nodeArgs, join(repository, path), ...args], {cwd, 'env': {...process.env, ...env}});
        const output = {'stdout': '', 'stderr': ''};
        for (const name of ['stdout', 'stderr']) {
            child[name].setEncoding('utf8').on('data', (text) => {
                output[name] += text;
                if (onOutput !== null) {
                    onOutput(output.stdout, child);
                }
            });
        }
        child.on('error', reject);
        child.on('close', (status) => resolve({status, ...output}));
        child.stdin.end(input);
    });
}


// A small, untrained voice model (the parity checks' - two speakers, male and female) - {manifest, weights (bytes)}
export function smallModel() {
    const {manifest, bin} = JSON.parse(readFileSync(join(repository, 'test/parity-inputs.json'), 'utf8')).export;
    return {manifest, 'weights': new Uint8Array(Buffer.from(bin, 'base64'))};
}


// Write a model as a packaged module
export function writeModule(path, {manifest, weights}) {
    writeFileSync(path, `export const manifest = ${JSON.stringify(manifest)};\n` +
        `export const encoding = 'raw';\nexport const weights = '${Buffer.from(weights).toString('base64')}';\n`);
}


// Write a model as an export (PATH.json and PATH.bin)
export function writeExport(path, {manifest, weights}) {
    writeFileSync(`${path}.json`, JSON.stringify(manifest));
    writeFileSync(`${path}.bin`, weights);
}


// Write a stand-in for lib/ in a directory, with the functions the performance tools call - a text's words are its frames,
// each {level, gain} (0.5 and the speaker's number, from 1), and a frame renders as one sample, its level times its gain.
// changes: a module's source over the default ({name: source}).
export function writeLib(directory, changes = {}) {
    const packageUrl = JSON.stringify(new URL('../lib/package.js', import.meta.url).href);
    const modules = {
        'lexicon': 'let pronounce = null;\nexport const setPronouncer = (value) => {\n    pronounce = value;\n};\n' +
            'export const textToPhrases = (text) => text.split(" ").map(pronounce);\n',
        'g2p': 'export const loadG2p = async ({weights}) => (word) => word + weights.length;\n',
        'package': `export {decodeBase64, inflateRaw} from ${packageUrl};\n` +
            'export const loadPackagedModel = async ({manifest}) => ({manifest});\n',
        'params': 'export const PARAMETERS = [{"name": "level", "low": 0, "high": 2}, {"name": "gain", "low": 0, "high": 1}];\n',
        'model': 'export const streamFrames = (model, text, {speaker}) => ({\n' +
            '    "chunks": text.split(" ").map(() => [[0.5, speaker + 1]]), "eq": null\n});\n',
        'render': 'export const render = (frames) => Float32Array.from(frames, ([level, gain]) => level * gain);\n' +
            'export const createRenderer = ({onBlock}) => ({"push": (frames) => onBlock(render(frames)), "end": () => null});\n',
        'synthesis': 'import {render} from "./render.js";\nimport {streamFrames} from "./model.js";\n' +
            'export const voiceSpeaker = (model, voice) => model.manifest.speakers.indexOf(voice);\n' +
            'export function* textBlocks(model, text, options) {\n    yield new Float32Array(2);\n' +
            '    yield render([...streamFrames(model, text, options).chunks].flat());\n}\n',
        'models/g2pModel': 'export const g2pModel = {"weights": "AAAA", "context": {"weights": "AAAA"}};\n',
        'models/voiceModel': 'export const manifest = {"speakers": ["male", "female"]};\n',
        ...changes
    };
    mkdirSync(join(directory, 'models'), {'recursive': true});
    writeFileSync(join(directory, 'package.json'), '{"type": "module"}\n');
    for (const [name, source] of Object.entries(modules)) {
        writeFileSync(join(directory, `${name}.js`), source);
    }
}
