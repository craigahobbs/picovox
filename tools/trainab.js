// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// make train-check's blind A/B - the voice lab (build/voicelab - make voicelab VOICELAB_TRAINED) served locally with its
// trials (tools/trainabreport.js): the trained voice against the shipped one, each of the package's voices speaking the
// one of its candidate texts (the panel's Harvard sentences and the recipe's listening samples texts) where the two
// voices' parameter frames differ most, with 3 repeats. The answers are saved as they're given (OUT/answers.json - a rerun
// resumes); when a round is answered - or finished early from the page (no audible difference) - the report and its
// recommendation (printed, and OUT/report.json), and the server exits. A rerun after a finished round starts the next
// round (a round not yet started is chosen again); the report counts every round. Ctrl-C prints the report so far.
//
//     node tools/trainab.js --lab build/voicelab --out build/train/listen [--summary build/train/eval/summary.json]
//         [--port 8770] [--open false - the browser not opened]

import {abReport, alignedDistance, chooseTrials, formatReport, frameFeatures, makeQuestions} from './trainabreport.js';
import {dirname, join, resolve} from 'node:path';
import {existsSync, mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {sentenceFrames, voiceTable} from '../lib/synthesis.js';
import {speechText, splitSentences} from '../lib/sentences.js';
import {Buffer} from 'node:buffer';
import {createServer} from 'node:http';
import {loadG2p} from '../lib/g2p.js';
import {loadPackagedModel} from '../lib/package.js';
import process from 'node:process';
import {sendFile} from './serve.js';
import {setPronouncer} from '../lib/lexicon.js';
import {spawn} from 'node:child_process';


// The repository root (tools/ is below it) - the panel texts and the recipe
const repository = resolve(dirname(fileURLToPath(import.meta.url)), '..');


// The programs that open a browser, by platform
const openers = {'darwin': 'open', 'linux': 'xdg-open'};


// Parse the command line
function parseArgs(argv) {
    const args = {'lab': 'build/voicelab', 'out': 'build/train/listen', 'summary': null, 'port': '8770', 'open': 'true'};
    for (let index = 0; index < argv.length; index += 2) {
        const name = argv[index].replace(/^--/, '');
        if (!(name in args) || index + 1 >= argv.length) {
            throw new Error('usage: node tools/trainab.js --lab DIR --out DIR [--summary PATH] [--port PORT] [--open false]');
        }
        args[name] = argv[index + 1];
    }
    return args;
}


// A JSON file's value, or a default when it's missing; written atomically
const readJSON = (path, missing) => (existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : missing);
function writeJSON(path, value) {
    writeFileSync(`${path}.tmp`, `${JSON.stringify(value, null, 1)}\n`);
    renameSync(`${path}.tmp`, path);
}


// A text's parameter frames in a voice - its sentences' frames, one after another
function textFrames(model, voice, text) {
    return splitSentences(text).flatMap((sentence) => [...sentenceFrames(model, speechText(sentence.text), {voice}).chunks].flat());
}


// The candidate trials - each voice speaking each text with the shipped and the trained voice model (the shipped G2P),
// and the distance of their frames
async function candidateTrials(labDir, texts) {
    const g2pModule = await import(pathToFileURL(join(repository, 'lib', 'models', 'g2pModel.js')).href);
    setPronouncer(await loadG2p(g2pModule.g2pModel));
    const shipped = await loadPackagedModel(await import(pathToFileURL(join(repository, 'lib', 'models', 'voiceModel.js')).href));
    const trained = await loadPackagedModel(await import(pathToFileURL(join(labDir, 'trained', 'voiceModel.js')).href));
    return voiceTable.flatMap(({key}) => texts.map((text) => ({
        'voice': key, text,
        'difference': alignedDistance(frameFeatures(textFrames(shipped, key, text)), frameFeatures(textFrames(trained, key, text)))
    })));
}


// The candidate texts - the panel's Harvard sentences and the recipe's listening samples texts
export function candidateTexts() {
    const panelTexts = readJSON(join(repository, 'tools', 'panel-texts.json'), null).texts;
    const recipe = readJSON(join(repository, 'train', 'data', 'train.json'), null);
    return [...panelTexts.filter((text) => text.kind === 'harvard'), ...recipe.samples.texts].map((text) => text.text);
}


// Main - ask the round's questions, and return the exit status when it's finished (options, for a test: stdout, the
// candidate texts, the platform, and spawn, which opens the browser)
export async function main(argv, {stdout = process.stdout, texts = candidateTexts(), platform = process.platform, run = spawn} = {}) {
    const args = parseArgs(argv);
    const labDir = resolve(args.lab);
    const print = (line) => stdout.write(`${line}\n`);

    // The trials - the earlier rounds', and a new round when they're all answered: each voice's candidate text that differs
    // most between the voices
    mkdirSync(args.out, {'recursive': true});
    const questionsPath = join(args.out, 'questions.json');
    const answersPath = join(args.out, 'answers.json');
    const reportPath = join(args.out, 'report.json');
    const questions = readJSON(questionsPath, []);
    const answers = readJSON(answersPath, {});
    const unanswered = () => questions.filter((question) => !(question.id in answers));

    // (a round with no answers yet hasn't started - it's chosen again, with the current trials)
    const started = new Set(questions.filter((question) => question.id in answers).map((question) => question.round));
    questions.splice(0, questions.length, ...questions.filter((question) => started.has(question.round)));
    if (unanswered().length === 0) {
        const round = questions.reduce((latest, question) => Math.max(latest, question.round), 0) + 1;
        print(`make train-check: choosing the trials - where the voices differ most, of ${voiceTable.length * texts.length} ` +
            `(${voiceTable.length} voices, ${texts.length} texts)`);
        const start = Date.now();
        const trials = chooseTrials(await candidateTrials(labDir, texts));
        const differences = trials.map((trial) => trial.difference);
        print(`make train-check: chose ${trials.length} trials in ${Math.round((Date.now() - start) / 1000)} s - their frames' ` +
            `differences ${Math.min(...differences).toFixed(3)} to ${Math.max(...differences).toFixed(3)}`);
        questions.push(...makeQuestions({trials, round}));
        writeJSON(questionsPath, questions);
    }

    // The A/B's end - the report, the server closed, and the exit status (main's)
    const {promise: finished, resolve: resolveFinished} = Promise.withResolvers();
    function finish(status) {
        report();
        server.close();
        process.off('SIGINT', interrupt);
        resolveFinished(status);
    }
    function interrupt() {
        print(`\nmake train-check: stopped - ${unanswered().length} trials unanswered (make train-check resumes)`);
        finish(130);
    }

    // The report - printed, and written to OUT/report.json - with the listener panel's scores (the gate's summary)
    function report() {
        const result = abReport(questions, answers);
        let panel = null;
        const summary = args.summary === null ? null : readJSON(args.summary, null);
        if (summary !== null) {
            const rows = Object.fromEntries(summary.rows.map((row) => [row.name, row]));
            panel = rows[summary.name] && rows[summary.against] ? {'trained': rows[summary.name], 'shipped': rows[summary.against]} : null;
        }
        writeJSON(reportPath, result);
        print(formatReport(result, panel).join('\n'));
    }

    // The server - the voice lab's files, and the A/B's API: the questions, the answers, an answer's post, and the round
    // finished early (no audible difference - its unanswered trials dropped, so a rerun starts the next round)
    const server = createServer((request, response) => {
        const send = (status, body) => {
            response.writeHead(status, {'Content-Type': 'application/json', 'Cache-Control': 'no-store'});
            response.end(body);
        };
        const url = new URL(request.url, 'http://localhost');
        if (request.method === 'GET' && url.pathname === '/api/questions') {
            send(200, JSON.stringify(questions));
        } else if (request.method === 'GET' && url.pathname === '/api/answers') {
            send(200, JSON.stringify(answers));
        } else if (request.method === 'POST' && url.pathname === '/api/finish') {
            const asked = questions.filter((question) => question.id in answers);
            questions.splice(0, questions.length, ...asked);
            writeJSON(questionsPath, questions);
            send(200, '{}');
            print('make train-check: finished early - no audible difference');
            finish(0);
        } else if (request.method === 'POST' && url.pathname.startsWith('/api/answers/')) {
            const chunks = [];
            request.on('data', (chunk) => chunks.push(chunk));
            request.on('end', () => {
                let id;
                let answer;
                try {
                    id = decodeURIComponent(url.pathname.slice('/api/answers/'.length));
                    if (!questions.some((question) => question.id === id)) {
                        send(404, '{}');
                        return;
                    }
                    answer = JSON.parse(Buffer.concat(chunks).toString('utf8'));
                } catch {
                    send(400, '{}');
                    return;
                }
                answers[id] = answer;
                writeJSON(answersPath, answers);
                send(200, '{}');
                if (unanswered().length === 0) {
                    finish(0);
                }
            });
        } else if (request.method === 'GET') {
            sendFile(response, labDir, url.pathname === '/' ? '/index.html' : url.pathname);
        } else {
            send(405, '{}');
        }
    });

    // Start - the address (and the browser, where one opens), and Ctrl-C's report so far
    server.listen(Number(args.port), '127.0.0.1', () => {
        const address = `http://localhost:${server.address().port}/`;
        const remaining = unanswered().length;
        print(`make train-check: the blind A/B - ${remaining} trials (about ${Math.ceil(remaining / 4)} minutes) at ${address} ` +
            '- the report prints here when you finish (Ctrl-C stops; a rerun resumes)');
        const opener = openers[platform];
        if (opener && args.open !== 'false') {
            run(opener, [address], {'stdio': 'ignore', 'detached': true}).on('error', () => null).unref();
        }
    });
    process.on('SIGINT', interrupt);
    return finished;
}


// The command line (the exit at once - a browser's open connection doesn't hold it)
if (import.meta.main) {
    process.exit(await main(process.argv.slice(2)));
}
