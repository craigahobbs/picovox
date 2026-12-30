// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// A text's words as the package says them with a G2P module - sentence by sentence, as tools/pronounce.js speaks a text -
// the text in, a JSON array of its words out: each {word, phones, ambiguous (a heteronym - its context network chose its
// reading), context (its sentence's seven words each side, the word in brackets)} (used by `python -m
// picovox_train.unseen`, the unseen texts' measure)
//
//     node tools/pronounceTokens.js lib/models/g2pModel.js < text.txt > tokens.json

import {setPronouncer, textToPhrases} from '../lib/lexicon.js';
import {speechText, splitSentences} from '../lib/sentences.js';
import {loadG2p} from '../lib/g2p.js';
import {pathToFileURL} from 'node:url';
import process from 'node:process';
import {text as readText} from 'node:stream/consumers';
import {resolve} from 'node:path';


// The words each side of a word in its context
const CONTEXT_WORDS = 7;


// A sentence's words, as they're said
function sentenceTokens(text, pronounce) {
    const words = textToPhrases(speechText(text)).flatMap((phrase) => phrase.words);
    const texts = words.map((word) => word.text);
    return words.map((word, index) => ({
        'word': word.text,
        'phones': word.phones.map((phone) => phone.ph + (phone.stress ?? '')).join(' '),
        'ambiguous': pronounce.ambiguous(word.text.replace(/'s$/u, '')),
        'context': [
            ...texts.slice(Math.max(0, index - CONTEXT_WORDS), index),
            `[${word.text}]`,
            ...texts.slice(index + 1, index + 1 + CONTEXT_WORDS)
        ].join(' ')
    }));
}


// Main - load the module and pronounce standard input's text
export async function main([modulePath], {stdin, stdout} = process) {
    const {g2pModel} = await import(pathToFileURL(resolve(modulePath)).href);
    const pronounce = await loadG2p(g2pModel);
    setPronouncer(pronounce);
    const sentences = splitSentences(await readText(stdin));
    stdout.write(`${JSON.stringify(sentences.flatMap((sentence) => sentenceTokens(sentence.text, pronounce)))}\n`);
}


// The command line
if (import.meta.main) {
    await main(process.argv.slice(2));
}
