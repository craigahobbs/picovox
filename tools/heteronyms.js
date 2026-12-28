// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// Heteronym, names, and capitals regression check - the sentences of train/data/heteronyms-test.json,
// train/data/names-test.json, and train/data/capitals-test.json through the package's front end (lib/lexicon.js
// textToPhrases with the G2P network as the pronouncer), each expected reading
// scored: right when the word's phones are one of the reading's variants (or match one without stress and no rejected
// variant's). Kinds: "default" (the reading a context-free G2P should give), "context" (another reading - needs the
// neighboring words), "missing" (no dictionary variant), "probe" (both readings of the context network's thin words, in
// sentences written apart from its seeds and collocations - its generalization beyond the context set), "names" (surnames,
// first names, and place names - verified pronunciations: the readers' audio, the dictionary's own derived forms, and
// well-established names), "acronym" (a word in capitals that is spelled - its letters' names: the G2P's spelled head),
// "shouted" (a word in capitals that is read - an emphasized word, a heading, or an acronym said as a word), and "exam"
// (train/data/heteronyms-exam.json - the heteronyms' exam: 8 sentences a reading of 82 words, written for the reading
// and checked blind, never training examples; each marked by what decides it - "decides": grammar or meaning - and
// where its clue is - "clue": near, within three words, or far). Prints one
// line and exits 1 when a kind's score is below its minimum (the make train gate): default 0.9, context 0.85, probe 0.7,
// missing 0, names the shipped module's score when it was added (it can only go up), acronym 0.9, shouted 0.95, exam
// 0.8. --show lists the misses (the exam's as its slices' scores, its words', and its misses plain and close - close:
// the reading said differs by stress alone or a final S or Z alone, or speakers say the sentence either way; --show-exam
// lists them too).
//
// node tools/heteronyms.js [-m modulePath] [--min-default 0.9] [--min-context 0.85] [--min-probe 0.7] [--min-missing 0]
//     [--min-names N] [--min-acronym 0.9] [--min-shouted 0.95] [--min-exam 0.8] [--show] [--show-exam]

import {setPronouncer, textToPhrases} from '../lib/lexicon.js';
import {loadG2p} from '../lib/g2p.js';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';


// A phone string without stress digits
function unstressed(phones) {
    return phones.replace(/\d/g, '');
}


// Whether a word's phones are the expected reading
export function isReading(phones, {accept, reject}) {
    if (accept.includes(phones)) {
        return true;
    }
    return accept.some((variant) => unstressed(variant) === unstressed(phones)) &&
        !reject.some((variant) => unstressed(variant) === unstressed(phones));
}


// The phones of a word's nth occurrence in a text, through the front end (null if the word isn't found)
export function wordPhones(text, word, occurrence = 1) {
    const words = textToPhrases(text).flatMap((phrase) => phrase.words).filter((item) => item.text === word);
    const found = words[occurrence - 1];
    return found ? found.phones.map(({ph, stress}) => (stress === null ? ph : `${ph}${stress}`)).join(' ') : null;
}


// Score the regression set with the current pronouncer - {kinds: {kind: {right, total}}, misses: [...]}
function scoreHeteronyms(items) {
    const kinds = {};
    const misses = [];
    for (const item of items) {
        const phones = wordPhones(item.text, item.word, item.occurrence);
        const right = phones !== null && isReading(phones, item);
        kinds[item.kind] ??= {'right': 0, 'total': 0};
        kinds[item.kind].total += 1;
        kinds[item.kind].right += right ? 1 : 0;
        if (!right) {
            misses.push({...item, phones});
        }
    }
    return {kinds, misses};
}


// The regression sets, and the exam
export const regressionSets = ['heteronyms-test.json', 'names-test.json', 'capitals-test.json', 'heteronyms-exam.json'].map(
    (name) => new URL(`../train/data/${name}`, import.meta.url)
);


// The gate's minimums - the default reading, the context-dependent readings and the probes, and the names (the shipped
// module's score - raised to 0.91 with the dictionary fixes, 67/73, and to 0.93 with Don Quixote's names, 80/86). The
// probes' minimum guards against a collapse, below their seeds' spread: the context network's seed alone moves its thin
// words' readings (on 2026-11-10's labels, seeds 1-4 scored 29, 34, 32, and 29 of 38 - 3 sentences wrong on every seed,
// 8 wrong on some; the 2026-11 study's four seeds 27-32), so a minimum at their mean (0.8 was 31) failed half the trainings
// (and make train's check doesn't compare the probes with the committed module's - picovox_train.context check)
// (the exam's minimum is a guard too: 2.0.8's module scores 0.85)
export const minimums = {
    'default': 0.9, 'context': 0.85, 'probe': 0.7, 'missing': 0, 'names': 0.93, 'acronym': 0.9, 'shouted': 0.95, 'exam': 0.8
};


// The one-line result - kinds' scores against their minimums, and whether any is below (or has no minimum - a kind
// without one, or a minimum that isn't a number, fails)
export function resultLine(kinds, kindMinimums) {
    const parts = [];
    const below = [];
    for (const [kind, {right, total}] of Object.entries(kinds)) {
        const share = right / total;
        if (!(share >= kindMinimums[kind])) {
            below.push(kind);
        }
        parts.push(`${kind} ${right}/${total} (${(100 * share).toFixed(1)}%, min ${kindMinimums[kind]})`);
    }
    const status = below.length ? ` - FAILED (${below.join(', ')})` : ' - ok';
    return {'line': `heteronyms: ${parts.join(', ')}${status}`, 'failed': below.length !== 0};
}


// How the phones said differ from the reading's - 'stress alone' (the same phones, stressed otherwise - spoken, and
// slight), 'S or Z alone' (the voices render the two nearly alike), or 'another sound' (the paper's Section 9.16: what
// a listener hears of a miss). A close miss is one of the first two, or of a sentence speakers say either way (not
// "firm") - a measure beside the exam's score, which counts every miss
export function missDifference(said, wanted) {
    const [saidPhones, wantedPhones] = [unstressed(String(said)).split(' '), unstressed(wanted).split(' ')];
    if (saidPhones.join(' ') === wantedPhones.join(' ')) {
        return 'stress alone';
    }
    const voicing = saidPhones.length === wantedPhones.length && saidPhones.every(
        (phone, index) => phone === wantedPhones[index] || (['S', 'Z'].includes(phone) && ['S', 'Z'].includes(wantedPhones[index]))
    );
    return voicing ? 'S or Z alone' : 'another sound';
}


// The exam's lines - its slices' scores (where the clue is, what decides), the words with a miss, the most first, and
// the misses plain and close
export function examLines(items, misses) {
    const exam = items.filter(({kind}) => kind === 'exam');
    const missed = new Set(misses.filter(({kind}) => kind === 'exam').map(({text}) => text));
    const slices = [];
    for (const [name, values] of [['clue', ['near', 'far']], ['decides', ['grammar', 'meaning']]]) {
        for (const value of values) {
            const slice = exam.filter((item) => item[name] === value);
            slices.push(`${value}: ${slice.filter(({text}) => !missed.has(text)).length} of ${slice.length}`);
        }
    }
    const words = new Map();
    for (const item of exam.filter(({text}) => missed.has(text))) {
        words.set(item.word, (words.get(item.word) ?? 0) + 1);
    }
    const ranked = [...words].sort((first, second) => second[1] - first[1]).map(([word, count]) => `${word} ${count}`);
    const examMisses = misses.filter(({kind}) => kind === 'exam').map(
        (miss) => ({...miss, 'difference': missDifference(miss.phones, miss.accept[0])})
    );
    const count = (test) => examMisses.filter(test).length;
    const close = [
        `stress alone ${count(({difference}) => difference === 'stress alone')}`,
        `S or Z alone ${count(({difference}) => difference === 'S or Z alone')}`,
        `said either way ${count(({difference, firm}) => difference === 'another sound' && !firm)}`
    ];
    const plain = count(({difference, firm}) => difference === 'another sound' && firm);
    return exam.length ? [
        `exam     ${slices.join(', ')}`, `exam     misses by word: ${ranked.join(', ')}`,
        `exam     misses: ${examMisses.length} - ${plain} plain, ${examMisses.length - plain} close (${close.join(', ')})`
    ] : [];
}


// Main - load the G2P module, score, print one line (and the misses with --show) - returns the exit status: 1 when a kind
// is below its minimum
export async function main(args, {stdout = process.stdout, sets = regressionSets} = {}) {
    const option = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
    const modulePath = option('-m', null);
    const {g2pModel} = await import(modulePath ? pathToFileURL(resolve(modulePath)).href : '../lib/models/g2pModel.js');
    setPronouncer(await loadG2p(g2pModel));
    const items = sets.flatMap((path) => JSON.parse(readFileSync(path, 'utf8')));
    const {kinds, misses} = scoreHeteronyms(items);
    const kindMinimums = {
        'default': Number(option('--min-default', minimums.default)),
        'context': Number(option('--min-context', minimums.context)),
        'probe': Number(option('--min-probe', minimums.probe)),
        'missing': Number(option('--min-missing', minimums.missing)),
        'names': Number(option('--min-names', minimums.names)),
        'acronym': Number(option('--min-acronym', minimums.acronym)),
        'shouted': Number(option('--min-shouted', minimums.shouted)),
        'exam': Number(option('--min-exam', minimums.exam))
    };
    const {line, failed} = resultLine(kinds, kindMinimums);
    stdout.write(`${line}\n`);
    if (args.includes('--show')) {
        for (const miss of misses.filter(({kind}) => kind !== 'exam' || args.includes('--show-exam'))) {
            const got = String(miss.phones).padEnd(22);
            stdout.write(`  ${miss.kind.padEnd(8)} ${miss.word.padEnd(10)} ${got} want ${miss.accept[0]}: ${miss.text}\n`);
        }
        stdout.write(examLines(items, misses).map((examLine) => `  ${examLine}\n`).join(''));
    }
    return failed ? 1 : 0;
}


// The command line
if (import.meta.main) {
    process.exitCode = await main(process.argv.slice(2));
}
