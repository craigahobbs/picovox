// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// Print texts as the package says them - sentence by sentence (lib/sentences.js splitSentences, each sentence's text
// for speaking - speechText: its dashes, its Roman numerals), each phrase's words as the front end speaks them
// (lib/lexicon.js textToPhrases: the numbers, abbreviations, and capitals expanded) with their phones, and its end. A
// word the G2P module finds ambiguous (a heteronym - its context network chose the reading, from its sentence's words
// alone) is marked "*". The first step of a listener's report (train/RUNBOOK.md Section 8): what is said, and which
// part of the package decided it.
//
//     node tools/pronounce.js [-m modulePath] "text" ...
//     node tools/pronounce.js [-m modulePath] < texts.txt

import {setPronouncer, textToPhrases} from '../lib/lexicon.js';
import {speechText, splitSentences} from '../lib/sentences.js';
import {loadG2p} from '../lib/g2p.js';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import {text as readText} from 'node:stream/consumers';
import {resolve} from 'node:path';


// A text's lines - the text, then each of its sentences' phrases' words (word[phones], a heteronym marked) and its end
function pronounceLines(text, pronounce) {
    const lines = [text];
    const phrases = splitSentences(text).flatMap((sentence) => textToPhrases(speechText(sentence.text)));
    for (const phrase of phrases) {
        const words = phrase.words.map((word) => {
            const phones = word.phones.map((phone) => phone.ph + (phone.stress ?? '')).join(' ');
            return `${word.text}${pronounce.ambiguous(word.text) ? '*' : ''}[${phones}]`;
        });
        lines.push(`    ${words.join(' ')} <${phrase.end}>`);
    }
    return lines;
}


// Main - load the G2P module and print the arguments' texts (or standard input's lines)
export async function main(argv, {stdin, stdout} = process) {
    const [modulePath, args] = argv[0] === '-m' ? [argv[1], argv.slice(2)] : [null, argv];
    const {g2pModel} = await import(modulePath ? pathToFileURL(resolve(modulePath)).href : '../lib/models/g2pModel.js');
    const pronounce = await loadG2p(g2pModel);
    setPronouncer(pronounce);
    const texts = args.length ? args : (await readText(stdin)).split('\n').filter((line) => line.trim() !== '');
    stdout.write(`${texts.flatMap((text) => pronounceLines(text, pronounce)).join('\n')}\n`);
}


// The command line
if (import.meta.main) {
    await main(process.argv.slice(2));
}
