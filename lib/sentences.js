// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// Text to sentences for speaking - the units of synthesis. Text is split into sentences (long ones at semicolons and
// colons, and paragraphs at blank lines), each spoken after a short pause - a longer one before a paragraph - and each
// sentence's typography is made speakable (dashes as pauses, ellipses as periods, Roman numerals as numbers).

/** @module picovox/lib/sentences */

import {isUnit, titleAbbreviations} from './lexicon.js';


// Sentences longer than this many characters are split at semicolons and colons (phrase boundaries)
const longSentenceChars = 200;


// Abbreviations that don't end sentences (and "No." before a number - "no." ends one)
const abbreviations = new Set([
    'mr', 'mrs', 'ms', 'dr', 'st', 'vs', 'etc', 'jr', 'sr', 'prof', 'mt', 'vol', 'fig', 'ch', 'esq', 'rev', 'capt', 'col', 'gen', 'lt'
]);


// A word that starts a sentence, next - after an initial's period, the sentence's end ("in the U.S. The law", "Plan B.
// We left" - not "the U.S. Army" or "John F. Kennedy")
const starterNext = new RegExp(`^\\s*["'\u201c\u2018(\\[]?(?:${[
    'The', 'A', 'An', 'He', 'She', 'It', 'They', 'We', 'You', 'I', 'His', 'Her', 'Its', 'Their', 'Our', 'My', 'This', 'That', 'These',
    'Those', 'There', 'Then', 'In', 'On', 'At', 'By', 'For', 'From', 'With', 'But', 'And', 'So', 'If', 'As', 'When', 'While', 'After',
    'Before', 'However', 'Although', 'Since', 'Yet', 'Or', 'What', 'Who', 'Why', 'How', 'Where', 'No', 'Not', 'Now'
].join('|')})(?=[\\s,])`);


// Whether an initial's period - a capital letter's, the text before it and after it - doesn't end its sentence: not the
// pronoun's ("said I." - "I" after a lowercase word, and no initial next: not "met I. M. Pei"), and no word that starts a
// sentence next
function isInitial(before, after) {
    if (/[a-z][,;:]?\s+I$/.test(before) && !/^\s*[A-Z]\./.test(after)) {
        return false;
    }
    return !starterNext.test(after);
}


// A lowercase word next, in the same paragraph - after "!" or "?", or a quotation's closing period, it continues the
// sentence: a quotation's attribution ('"Help!" he screamed.') or an exclamation's run-on ('Alas! poor Yorick.')
const lowercaseNext = /[ \t\r]*\n?[ \t\r]*\p{Ll}/uy;


// Whether a paragraph break - a blank line (a line of spaces and tabs) - starts at an index
const paragraphBreak = /\n[ \t\r]*\n/y;
function isParagraphBreak(text, index) {
    paragraphBreak.lastIndex = index;
    return paragraphBreak.test(text);
}


/**
 * A sentence of text, from {@link splitSentences}
 *
 * @typedef {Object} Sentence
 * @property {number} index - The sentence's index in the text's sentences
 * @property {number} start - The sentence's start offset in the text
 * @property {number} end - The sentence's end offset in the text
 * @property {string} text - The sentence's text, trimmed, with its runs of whitespace as single spaces
 * @property {boolean} paragraphStart - Whether the sentence starts a paragraph (the text's first sentence does)
 */


/**
 * Split text into sentences - long sentences at semicolons and colons, and paragraphs at blank lines. A lowercase word
 * after "!" or "?" (or a quotation's closing period) continues its sentence - a quotation's attribution ('"Help!" he
 * screamed.') is the quotation's sentence. Text without a letter or a digit isn't a sentence.
 *
 * @param {string} text - The text
 * @returns {Sentence[]} The sentences
 */
export function splitSentences(text) {
    const sentences = [];
    let start = 0;
    let paragraphStart = true;
    const addSentence = (end, endsParagraph) => {
        const sentenceText = text.slice(start, end);
        if (/[A-Za-z0-9]/.test(sentenceText)) {
            const leading = sentenceText.length - sentenceText.trimStart().length;
            sentences.push({
                'index': sentences.length, 'start': start + leading, 'end': start + sentenceText.trimEnd().length,
                'text': sentenceText.trim().replace(/\s+/g, ' '), paragraphStart
            });
            paragraphStart = false;
        }
        if (endsParagraph) {
            paragraphStart = true;
        }
        start = end;
    };
    for (let ix = 0; ix < text.length; ix++) {
        const char = text[ix];
        if (char === '\n' && isParagraphBreak(text, ix)) {
            addSentence(ix, true);
        } else if ((char === ';' || char === ':') && ix - start > longSentenceChars && /\s/.test(text[ix + 1] || ' ')) {
            addSentence(ix + 1, false);
        } else if ('.!?'.includes(char)) {
            let end = ix + 1;
            while (end < text.length && '.!?"\')]”’'.includes(text[end])) {
                end++;
            }
            if (end < text.length && !/\s/.test(text[end])) {
                continue;
            }
            lowercaseNext.lastIndex = end;
            if ((char !== '.' || /["'\u201d\u2019]/.test(text.slice(ix + 1, end))) && lowercaseNext.test(text)) {
                continue;
            }
            if (char === '.') {
                // a.m. and p.m., a dotted abbreviation in lowercase ("r.p.m."), and a unit after a number ("5 ft. tall",
                // "1/4 in. below") end a sentence only before a word that isn't lowercase - "i.e.", "e.g.", and "a.k.a."
                // never; an abbreviation doesn't end one, nor an initial (isInitial)
                const before = text.slice(Math.max(start, ix - 20), ix);
                const after = text.slice(end, end + 40);
                if (/(?:^|[^A-Za-z.])(?:i\.e|e\.g|a\.k\.a)$/i.test(before)) {
                    continue;
                } else if (/\b[AaPp]\.[Mm]$/.test(before) || /(?:^|[^A-Za-z.])(?:[A-Za-z]\.)+[a-z]$/.test(before) ||
                    isUnit(before.match(/\d[ \t]*([A-Za-z]+)$/)?.[1])) {
                    if (/^\s*[a-z]/.test(after)) {
                        continue;
                    }
                } else {
                    const word = before.match(/([A-Za-z]+)$/);
                    if (word !== null && (abbreviations.has(word[1].toLowerCase()) ||
                        (Object.hasOwn(titleAbbreviations, word[1]) && /^\s*[A-Z]/.test(after)) ||
                        (/^[A-Z]$/.test(word[1]) && isInitial(before, after)) || (/^no$/i.test(word[1]) && /^\s*\d/.test(after)))) {
                        continue;
                    }
                }
            }
            addSentence(end, false);
            ix = end - 1;
        }
    }
    addSentence(text.length, true);
    return sentences;
}


// Headings numbered with Roman numerals ('Chapter IV') - the label and the numeral
const headingLabels = [
    'Chapter', 'CHAPTER', 'Book', 'BOOK', 'Part', 'PART', 'Volume', 'VOLUME', 'Act', 'ACT', 'Scene', 'SCENE', 'Stave', 'STAVE',
    'Letter', 'LETTER', 'Canto', 'CANTO', 'Section', 'SECTION'
];
const romanHeadingPattern = new RegExp(`\\b(${headingLabels.join('|')})\\s+([IVXLCDM]+)\\b`, 'g');

// Roman numerals elsewhere ('World War II', 'Henry VIII') - an uppercase numeral of two or more letters, written as a
// numeral is (CMXC, not XM), with an I, V, or X (not the abbreviations CC, CD, DC, MC, MD, and MM), and not a word (MIX,
// and MI, DI, MV, and DV - numerals no book writes)
const romanPattern = /\b[IVXLCDM]{2,}\b/g;
const romanNumeralPattern = /^(?=.*[IVX])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$/;
const romanWords = new Set(['MIX', 'MI', 'DI', 'MV', 'DV']);


// A Roman numeral's value
function romanValue(roman) {
    const values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000};
    let total = 0;
    for (let ix = 0; ix < roman.length; ix++) {
        const value = values[roman[ix]];
        total += ix + 1 < roman.length && values[roman[ix + 1]] > value ? -value : value;
    }
    return total;
}


/**
 * A span of a sentence, from {@link quoteSpans}
 *
 * @typedef {Object} SentenceSpan
 * @property {string} text - The span's text, trimmed (a quoted span with its quotation marks)
 * @property {?number} quotation - The quotation's index in the text's quotations (null for an unquoted span) - a
 *     quotation's spans are its quoted spans, in one sentence or across several
 */


// A closing double quotation mark - ” or a straight quote after a non-space and before a space, punctuation, or the end
function isCloser(text, index) {
    if (text[index] === '\u201d') {
        return true;
    }
    return text[index] === '"' && /\S/.test(text[index - 1] ?? ' ') && /^(?:[\s.,;:!?\u2014-]|$)/.test(text.slice(index + 1, index + 2));
}


/**
 * Sentences' spans - each sentence split at its double quotation marks (curly or straight) into quoted and unquoted
 * spans, the quotations numbered. A quotation runs across sentences until it closes, and a paragraph starts outside one
 * - unless its first quotation mark closes one; a speech's paragraph left open continues in the next paragraph's
 * opening quotation (one speaker's quotation). Single quotation marks aren't quotations (the closing one is the
 * apostrophe).
 *
 * @param {Sentence[]} sentences - The sentences ({@link splitSentences})
 * @returns {SentenceSpan[][]} Each sentence's spans, in order
 */
export function quoteSpans(sentences) {
    let inside = false;
    let quotation = -1;
    let continued = false;
    return sentences.map((sentence, index) => {
        // A paragraph's start - outside a quotation, unless the paragraph's first quotation mark closes one (a speech left
        // open in the last paragraph continues in this one's opening quotation)
        if (sentence.paragraphStart) {
            continued = inside && /^[\u201c"]/.test(sentence.text);
            inside = false;
            for (let next = index; next < sentences.length && (next === index || !sentences[next].paragraphStart); next++) {
                const mark = sentences[next].text.search(/[\u201c\u201d"]/);
                if (mark >= 0) {
                    inside = isCloser(sentences[next].text, mark);
                    break;
                }
            }
            if (inside) {
                quotation++;
            }
        }

        // The sentence's spans
        const {text} = sentence;
        const spans = [];
        let current = '';
        const push = () => {
            const trimmed = current.trim();
            if (trimmed !== '') {
                spans.push({'text': trimmed, 'quotation': inside ? quotation : null});
            }
            current = '';
        };
        for (let ix = 0; ix < text.length; ix++) {
            const char = text[ix];
            if (!inside && (char === '\u201c' || (char === '"' && !isCloser(text, ix)))) {
                push();
                inside = true;
                quotation += continued ? 0 : 1;
                continued = false;
                current = char;
            } else if (inside && (char === '\u201d' || char === '"')) {
                current += char;
                push();
                inside = false;
            } else {
                current += char;
            }
        }
        push();
        return spans;
    });
}


/**
 * A sentence's text for speaking - an en dash between numbers as "to" ('1812–15' to '1812 to 15'), other dashes as
 * pauses (em and en dashes, a hyphen with spaces around it - 'the page - its text' - and a double hyphen), ellipses
 * as periods, no invisible formatting characters, and Roman numerals as numbers ('Chapter IV' to 'Chapter 4', 'World
 * War II' to 'World War 2', 'World War I' to 'World War 1')
 *
 * @param {string} text - The sentence's text
 * @returns {string} The text to speak
 */
export function speechText(text) {
    return text.
        replace(/[\u2060\u00ad\u200b\ufeff]/g, '').
        replace(/[\u200a\u2009\u202f\u00a0]/g, ' ').
        replace(/(\d)\s*\u2013\s*(?=\d)/g, '$1 to ').
        replace(/\s*[\u2014\u2013]+\s*|\s+-\s+|\s*-{2,}\s*/g, ', ').
        replace(/\u2026/g, '...').
        replace(romanHeadingPattern, (match, label, roman) => `${label} ${romanValue(roman)}`).
        replace(/^([IVXLCDM]+)\.$/, (match, roman) => `${romanValue(roman)}.`).
        replace(/\b(World War|WORLD WAR) I\b/g, '$1 1').
        replace(romanPattern, (roman) => (romanNumeralPattern.test(roman) && !romanWords.has(roman) ? `${romanValue(roman)}` : roman));
}
