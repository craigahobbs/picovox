// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {
    dottedNumberWords, isUnit, moneyWords, numberTokenWords, numberWords, phoneWords, setPronouncer, simpleFractionWords, textToPhrases,
    timeWords, webWords, whWords, yearWords
} from '../lib/lexicon.js';
import {strict as assert} from 'node:assert';
import {g2pModel} from '../lib/models/g2pModel.js';
import {loadG2p} from '../lib/g2p.js';
import test from 'node:test';


// The phones of a phrase's words as ARPAbet strings (stress digits appended)
function wordPhones(phrase) {
    return phrase.words.map((word) => word.phones.map(({ph, stress}) => (stress === null ? ph : `${ph}${stress}`)).join(' '));
}


// The texts of a phrase's words
function wordTexts(phrase) {
    return phrase.words.map((word) => word.text);
}


// A small pronouncer - a few words' phones
const miniPhones = {
    'walk': ['W', 'AO1', 'K'], 'box': ['B', 'AA1', 'K', 'S'], 'quick': ['K', 'W', 'IH1', 'K'], 'the': ['DH', 'AH0'],
    'have': ['HH', 'AE1', 'V']
};
function miniPronouncer(word) {
    return miniPhones[word];
}


// The module has no pronouncer until it's set
const noPronouncerError = {'message': 'No pronouncer - call setPronouncer(pronounce) first'};
assert.throws(() => textToPhrases('walk'), noPronouncerError);


// The module's pronouncer - the G2P network, as the package sets it
const g2pPronouncer = await loadG2p(g2pModel);
setPronouncer(g2pPronouncer);


// Unset the module's pronouncer for a test
function unsetPronouncer(context) {
    setPronouncer(null);
    context.after(() => setPronouncer(g2pPronouncer));
}


test('lexicon.textToPhrases, no pronouncer', (context) => {
    unsetPronouncer(context);
    assert.throws(() => textToPhrases('walk'), noPronouncerError);

    // Unset again
    setPronouncer(miniPronouncer);
    assert.deepEqual(wordPhones(textToPhrases('walk')[0]), ['W AO1 K']);
    setPronouncer(null);
    assert.throws(() => textToPhrases('walk'), noPronouncerError);
});


test('lexicon.setPronouncer', (context) => {
    unsetPronouncer(context);

    // The pronouncer pronounces every word - function words lose their stress
    const words = [];
    setPronouncer((word) => {
        words.push(word);
        return word === 'the' ? ['DH', 'IY1'] : ['B', 'AA1', 'K', 'S'];
    });
    assert.deepEqual(wordPhones(textToPhrases('the walk')[0]), ['DH IY0', 'B AA1 K S']);
    assert.deepEqual(words, ['the', 'walk']);

    // Setting it again replaces it
    setPronouncer(miniPronouncer);
    assert.deepEqual(wordPhones(textToPhrases('the walk')[0]), ['DH AH0', 'W AO1 K']);
});


test('lexicon.setPronouncer, readings from context', (context) => {
    unsetPronouncer(context);

    // An ambiguous word takes the reading the pronouncer chooses from the text's items (its words and phrase-end marks)
    const choices = [];
    const pronounce = (word, reading = 0) => {
        if (word === 'read') {
            return reading === 1 ? ['R', 'IY1', 'D'] : ['R', 'EH1', 'D'];
        }
        return ['W', 'ER1', 'D'];
    };
    pronounce.ambiguous = (word) => word === 'read';
    pronounce.chooseReading = (items, index) => {
        choices.push([items, index]);
        return items[index - 1] === 'will' ? 1 : 0;
    };
    setPronouncer(pronounce);
    const phrases = textToPhrases('I will read; I read it. Read!');
    assert.deepEqual(phrases.map(wordPhones), [['W ER0 D', 'W ER0 D', 'R IY1 D'], ['W ER0 D', 'R EH1 D', 'W ER0 D'], ['R EH1 D']]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['comma', 'period', 'exclamation']);
    const items = ['i', 'will', 'read', ',', 'i', 'read', 'it', '.', 'read', '!'];
    assert.deepEqual(choices, [[items, 2], [items, 5], [items, 8]]);

    // A capitalized word not first in its sentence is marked in the items
    choices.length = 0;
    textToPhrases('Read it. I Read, Read; Read and JavaScript');
    const marked = ['read', 'it', '.', 'i', 'read*', ',', 'read*', ',', 'read*', 'and', 'java*', 'script*', '.'];
    assert.deepEqual(choices, [[marked, 0], [marked, 4], [marked, 6], [marked, 8]]);
});


test('lexicon.setPronouncer, possessives', (context) => {
    unsetPronouncer(context);

    // A possessive (a contraction's -s too) is its word's phones with its -s - IH0 Z after a sibilant, S after another
    // voiceless consonant, else Z: the pronouncer is asked of the word, so a possessive is said as its word is (a word of
    // one letter is asked whole)
    const asked = [];
    const choices = [];
    const phones = {
        'fox': ['F', 'AA1', 'K', 'S'], 'judge': ['JH', 'AH1', 'JH'], 'pat': ['P', 'AE1', 'T'], 'gabe': ['G', 'EY1', 'B'],
        'it': ['IH1', 'T'], 'p\'s': ['P', 'IY1', 'Z']
    };
    const pronounce = (word, reading = 0) => {
        asked.push(word);
        return word === 'read' ? [['R', 'EH1', 'D'], ['R', 'IY1', 'D']][reading] : (phones[word] ?? ['W', 'ER1', 'D']);
    };
    pronounce.ambiguous = (word) => word === 'read';
    pronounce.chooseReading = (items, index) => {
        choices.push([items, index]);
        return items[index - 1] === 'the' ? 1 : 0;
    };
    setPronouncer(pronounce);
    assert.deepEqual(textToPhrases('The fox\'s, the judge\'s, Pat\'s, Gabe\'s: it\'s P\'s').map(wordPhones),
        [['W ER0 D', 'F AA1 K S IH0 Z'], ['W ER0 D', 'JH AH1 JH IH0 Z'], ['P AE1 T S'], ['G EY1 B Z'], ['IH1 T S', 'P IY1 Z']]);
    assert.deepEqual(asked, ['the', 'fox', 'the', 'judge', 'pat', 'gabe', 'it', 'p\'s']);

    // An ambiguous word's possessive takes the reading its context chooses for the word - the items' word in its place,
    // its capital's mark kept
    assert.deepEqual(textToPhrases('The read\'s end. He saw Read\'s end').map(wordPhones),
        [['W ER0 D', 'R IY1 D Z', 'W ER1 D'], ['W ER0 D', 'W ER1 D', 'R EH1 D Z', 'W ER1 D']]);
    assert.deepEqual(choices, [
        [['the', 'read', 'end', '.', 'he', 'saw', 'read\'s*', 'end', '.'], 1],
        [['the', 'read\'s', 'end', '.', 'he', 'saw', 'read*', 'end', '.'], 6]
    ]);
});


test('lexicon.setPronouncer, words in capitals', (context) => {
    unsetPronouncer(context);

    // A word in capitals the pronouncer finds spelled is its letters' names ("a" as "ay", "i" as "eye") - asked only of
    // words in capitals (two letters or more), and a spelled word isn't a function word or an ambiguous one. The
    // pronouncer: "ai" is spelled, "us" alone among lowercase words
    const asked = new Set();
    const letters = {'ay': ['EY1'], 'eye': ['AY1'], 't': ['T', 'IY1'], 'u': ['Y', 'UW1'], 's': ['EH1', 'S']};
    const pronounce = (word, reading = 0) => letters[word] ?? (reading === 1 ? ['R', 'IY1', 'D'] : ['W', 'ER1', 'D']);
    pronounce.ambiguous = (word) => word === 'us' || word === 'read';
    pronounce.chooseReading = () => 1;
    pronounce.spelled = (word, beside) => {
        asked.add(`${word} ${beside}`);
        return word === 'ai' || (word === 'us' && !beside);
    };
    setPronouncer(pronounce);
    const phrases = textToPhrases('The AI, US. It is NOT ait; I read. A US');
    assert.deepEqual(phrases.map(wordTexts), [['the', 'ai'], ['us'], ['it', 'is', 'not', 'ait'], ['i', 'read'], ['a', 'us']]);
    assert.deepEqual(phrases.map(wordPhones), [
        ['W ER0 D', 'EY1 AY1'], ['Y UW1 EH1 S'], ['W ER0 D', 'W ER0 D', 'W ER1 D', 'W ER1 D'], ['W ER0 D', 'R IY1 D'],
        ['W ER0 D', 'Y UW1 EH1 S']
    ]);
    assert.deepEqual([...asked].toSorted(), ['ai false', 'not false', 'us false']);

    // Beside words in capitals that are read - its neighbors in its phrase, both if it has two - a word is asked as one
    // beside them ("us" is read); beside a lowercase word or a spelled one, as one alone. A capital letter alone is read
    assert.deepEqual(textToPhrases('NOT US, the US AI. US, NOT them; NOT US AI, tell US A lie, NOT US A').map(wordPhones), [
        ['W ER1 D', 'R IY0 D'], ['W ER0 D', 'Y UW1 EH1 S', 'EY1 AY1'], ['Y UW1 EH1 S'], ['W ER1 D', 'W ER0 D'],
        ['W ER1 D', 'Y UW1 EH1 S', 'EY1 AY1'], ['W ER1 D', 'Y UW1 EH1 S', 'W ER0 D', 'W ER1 D'], ['W ER1 D', 'R IY0 D', 'W ER0 D']
    ]);
    assert.deepEqual([...asked].toSorted(), ['ai false', 'ai true', 'not false', 'not true', 'us false', 'us true']);

    // A spelled word's -s follows its last letter's name ("AIs", "US's" - the pronouncer is asked of the capitals)
    asked.clear();
    assert.deepEqual(textToPhrases('AIs, the US\'s nots').map(wordPhones),
        [['EY1 AY1 Z'], ['W ER0 D', 'Y UW1 EH1 S IH0 Z', 'W ER1 D']]);
    assert.deepEqual([...asked].toSorted(), ['ai false', 'us false']);

    // A pronouncer without a spelled head reads every word
    setPronouncer(miniPronouncer);
    assert.deepEqual(wordPhones(textToPhrases('THE BOX')[0]), ['DH AH0', 'B AA1 K S']);
});


test('lexicon.textToPhrases, words in capitals', () => {
    // The G2P network's spelled head - an acronym is spelled, a word in capitals read
    assert.deepEqual(wordPhones(textToPhrases('The AI and the TOC.')[0]), ['DH AH0', 'EY1 AY1', 'AH0 N D', 'DH AH0', 'T IY1 OW1 S IY1']);
    assert.deepEqual(wordPhones(textToPhrases('I did NOT say STOP!')[0]), ['AY0', 'D IH0 D', 'N AA1 T', 'S EY1', 'S T AA1 P']);
    assert.deepEqual(wordPhones(textToPhrases('the ai')[0]), ['DH AH0', 'AY1']);

    // A common word that, alone in capitals, is an acronym - read beside a word in capitals
    assert.deepEqual(wordPhones(textToPhrases('The US and AD.')[0]), ['DH AH0', 'Y UW1 EH1 S', 'AH0 N D', 'EY1 D IY1']);
    assert.deepEqual(wordPhones(textToPhrases('LEAVE US ALONE!')[0]), ['L IY1 V', 'AH0 S', 'AH0 L OW1 N']);
    assert.deepEqual(wordPhones(textToPhrases('The CEOs met IBM\'s board.')[0]),
        ['DH AH0', 'S IY1 IY1 OW1 Z', 'M EH1 T', 'AY1 B IY1 EH1 M Z', 'B AO1 R D']);
});


test('lexicon.textToPhrases, initials', () => {
    // An initial - a capital letter with its period - is its letter's name, and doesn't end the phrase
    const phrases = textToPhrases('Dr. A. B. Jones met I. M. Pei in the U.S. capital. Plan a. Then b');
    assert.deepEqual(phrases.map(wordTexts), [
        ['doctor', 'ay', 'b', 'jones', 'met', 'eye', 'm', 'pei', 'in', 'the', 'u', 's', 'capital'], ['plan', 'a'], ['then', 'b']
    ]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['period', 'period', 'period']);
    assert.deepEqual(wordPhones(phrases[0]).slice(1, 3), ['EY1', 'B IY1']);

    // A sentence's last initial ends it
    assert.deepEqual(textToPhrases('It was Dr. X.').map(wordTexts), [['it', 'was', 'doctor', 'x']]);

    // "I." after a lowercase word, and not before an initial, is the pronoun
    assert.deepEqual(textToPhrases('So was I. M. Pei, said I. Asimov').map(wordTexts),
        [['so', 'was', 'eye', 'm', 'pei'], ['said', 'i'], ['asimov']]);
    assert.deepEqual(textToPhrases('So was I. then, said I, he').map(wordTexts), [['so', 'was', 'i'], ['then'], ['said', 'i'], ['he']]);
    assert.deepEqual(textToPhrases('I. Asimov, said I.').map(wordTexts), [['eye', 'asimov'], ['said', 'i']]);
});


test('lexicon.textToPhrases, the letter A', () => {
    // A capital "A" after a word in its line is the letter's name - a note, "vitamin A" - but before another capitalized
    // word a title's article, unless that word is a note's
    assert.deepEqual(textToPhrases('He held A minor, then an A sharp; vitamin A, from A to B, in A Major. Plan  A').map(wordTexts), [
        ['he', 'held', 'ay', 'minor'], ['then', 'an', 'ay', 'sharp'], ['vitamin', 'ay'], ['from', 'ay', 'to', 'b'],
        ['in', 'ay', 'major'], ['plan', 'ay']
    ]);
    assert.deepEqual(textToPhrases('A minor problem: A dog read A Tale of Two Cities, "A man," THIS IS A TEST\nA line').map(wordTexts), [
        ['a', 'minor', 'problem'], ['a', 'dog', 'read', 'a', 'tale', 'of', 'two', 'cities'], ['a', 'man'],
        ['this', 'is', 'a', 'test', 'a', 'line']
    ]);

    // (the letter is stressed - not a function word; after a word in capitals, a shout's article)
    const [phrase] = textToPhrases('the Us A team, TELL US A story');
    assert.deepEqual(phrase.words.map((word) => word.text), ['the', 'us', 'ay', 'team']);
    assert.equal(phrase.words[2].phones.some((phone) => phone.stress === 1), true);
    assert.deepEqual(wordTexts(textToPhrases('TELL US A story')[0]), ['tell', 'us', 'a', 'story']);
});


test('lexicon.textToPhrases, units', () => {
    // A unit after a number is its words - the plural, but after 1; "sq" and "cu" before one are square and cubic
    assert.deepEqual(textToPhrases('996 KB, 1 kB, 1.5 MB, 10 GB, and 2 TB').map(wordTexts), [
        ['nine', 'hundred', 'ninety', 'six', 'kilobytes'], ['one', 'kilobyte'], ['one', 'point', 'five', 'megabytes'],
        ['ten', 'gigabytes'], ['and', 'two', 'terabytes']
    ]);

    // "in" after a number is inches where it can't be the preposition - with its period, last in its phrase, or before a
    // dimension; a simple fraction's unit ("1/4 in." as one quarter of an inch); spoons
    assert.deepEqual(textToPhrases('Its diameter: 3 in').map(wordTexts), [['its', 'diameter'], ['three', 'inches']]);
    assert.deepEqual(textToPhrases('At least 1/4 in. below, 1/2 cm (2 in) and 1 1/2 in wide, 3 in x 4 in').map(wordTexts), [
        ['at', 'least', 'one', 'quarter', 'of', 'an', 'inch', 'below'], ['one', 'half', 'of', 'a', 'centimeter'],
        ['two', 'inches'], ['and', 'one', 'and', 'one', 'half', 'inches', 'wide'], ['three', 'inches', 'x', 'four', 'inches']
    ]);
    assert.deepEqual(textToPhrases('3 in the morning, 1 in 10, 1 in.').map(wordTexts), [
        ['three', 'in', 'the', 'morning'], ['one', 'in', 'ten'], ['one', 'inch']
    ]);
    assert.deepEqual(textToPhrases('3 in, 4 in, 1 in, one out').map(wordTexts), [
        ['three', 'inches'], ['four', 'inches'], ['one', 'in'], ['one', 'out']
    ]);
    assert.deepEqual(textToPhrases('Let 3 in,').map(wordTexts), [['let', 'three', 'in']]);
    assert.deepEqual(textToPhrases('1 sq mi, 1/2 sq mi, 2 Tbsp, 1 tsp, and 5 ft. tall').map(wordTexts), [
        ['one', 'square', 'mile'], ['one', 'half', 'of', 'a', 'square', 'mile'], ['two', 'tablespoons'], ['one', 'teaspoon'],
        ['and', 'five', 'feet', 'tall']
    ]);
    assert.deepEqual(textToPhrases('5 ft.').map((phrase) => phrase.end), ['period']);
    assert.deepEqual(textToPhrases('5 cy of gravel and 1 cy of sand').map(wordTexts), [
        ['five', 'cubic', 'yards', 'of', 'gravel', 'and', 'one', 'cubic', 'yard', 'of', 'sand']
    ]);

    // "C" or "c" after a number is cups where it can't be another's symbol - after a simple fraction, or after a whole
    // number to 12 before a word that isn't a function word; a fraction of a kitchen measure is read plainly
    assert.deepEqual(textToPhrases('1/2  C  butter, 1 1/2 c. sugar, 3/4 C. milk, 2 C flour, 1/4 tsp salt, 12 c broth').map(wordTexts), [
        ['one', 'half', 'cup', 'butter'], ['one', 'and', 'one', 'half', 'cups', 'sugar'], ['three', 'quarters', 'cup', 'milk'],
        ['two', 'cups', 'flour'], ['one', 'quarter', 'teaspoon', 'salt'], ['twelve', 'cups', 'broth']
    ]);
    const notCups = 'c is a letter, At 180 C until done, 20 C in the shade, 13 C flour, 1.5 C warmer, 2 C, vitamin C, 5 C';
    assert.deepEqual(textToPhrases(notCups).map(wordTexts), [
        ['c', 'is', 'a', 'letter'],
        ['at', 'one', 'hundred', 'eighty', 'c', 'until', 'done'], ['twenty', 'c', 'in', 'the', 'shade'], ['thirteen', 'c', 'flour'],
        ['one', 'point', 'five', 'c', 'warmer'], ['two', 'c'], ['vitamin', 'c'], ['five', 'c']
    ]);
    assert.deepEqual(textToPhrases('Add 1/2 C. Then stir').map((phrase) => phrase.end), ['period', 'period']);
    assert.deepEqual(textToPhrases(', km and , 5 km').map(wordTexts), [['km', 'and'], ['five', 'kilometers']]);
    assert.deepEqual(textToPhrases('It is 40,075 km around, 5 mi or 1 km wide, 660 ft. It weighs 1.5 kg').map(wordTexts), [
        ['it', 'is', 'forty', 'thousand', 'seventy', 'five', 'kilometers', 'around'], ['five', 'miles', 'or', 'one', 'kilometer', 'wide'],
        ['six', 'hundred', 'sixty', 'feet'], ['it', 'weighs', 'one', 'point', 'five', 'kilograms']
    ]);
    assert.deepEqual(textToPhrases('93,000 sq mi, 530 cu mi, 27 GW, 55 mph, 5 mL and 5 sq of it').map(wordTexts), [
        ['ninety', 'three', 'thousand', 'square', 'miles'], ['five', 'hundred', 'thirty', 'cubic', 'miles'],
        ['twenty', 'seven', 'gigawatts'],
        ['fifty', 'five', 'miles', 'per', 'hour'], ['five', 'milliliters', 'and', 'five', 'sq', 'of', 'it']
    ]);

    // Not after a number, or not as the unit is written, it's a word
    assert.deepEqual(textToPhrases('A km away, 4G and 5 Ma ago').map(wordTexts),
        [['a', 'km', 'away'], ['four', 'g', 'and', 'five', 'ma', 'ago']]);
    assert.deepEqual(textToPhrases('km away at 10 ft/s over 5 sq').map(wordTexts),
        [['km', 'away', 'at', 'ten', 'feet', 'per', 'second', 'over', 'five', 'sq']]);

    // Units with a slash or a power, and degrees
    const text = 'At 90 km/h, 1 m/s, 240,000 km2, 3 m³ and 1 ft2 at 0 °C (32 °F), a 350° view, 1° off';
    assert.deepEqual(textToPhrases(text).map(wordTexts), [
        ['at', 'ninety', 'kilometers', 'per', 'hour'], ['one', 'meter', 'per', 'second'],
        ['two', 'hundred', 'forty', 'thousand', 'square', 'kilometers'], ['three', 'cubic', 'meters', 'and', 'one', 'square', 'foot', 'at',
            'zero', 'degrees', 'celsius'], ['thirty', 'two', 'degrees', 'fahrenheit'],
        ['a', 'three', 'hundred', 'fifty', 'degrees', 'view'], ['one', 'degree', 'off']
    ]);

    // In capitals they aren't units - the letters and the number
    assert.deepEqual(textToPhrases('On the M2, the M² and KM/H').map(wordTexts),
        [['on', 'the', 'm', 'two'], ['the', 'm', 'and', 'km', 'h']]);
});


test('lexicon.textToPhrases, symbols', () => {
    // The symbols read as words - a minus sign before a number (a hyphen only after a space or an opening parenthesis)
    assert.deepEqual(textToPhrases('Tom & Jerry: 2 + 2 = 4, 3 × 5, ±2 ≈ 2, ~500, <10 and >5, a < b').map(wordTexts), [
        ['tom', 'and', 'jerry'], ['two', 'plus', 'two', 'equals', 'four'], ['three', 'times', 'five'],
        ['plus', 'or', 'minus', 'two', 'approximately', 'two'], ['about', 'five', 'hundred'],
        ['less', 'than', 'ten', 'and', 'greater', 'than', 'five'], ['a', 'b']
    ]);
    assert.deepEqual(textToPhrases('−5 °C, -3 (-2) and 1939-45 − x').map(wordTexts), [
        ['minus', 'five', 'degrees', 'celsius'], ['minus', 'three'], ['minus', 'two'],
        ['and', 'nineteen', 'thirty', 'nine', 'to', 'forty', 'five', 'x']
    ]);
});


test('lexicon.textToPhrases, dotted abbreviations', () => {
    // A dotted abbreviation is its letters' names - "i.e." and "e.g." their words - and doesn't end the phrase
    const phrases = textToPhrases('He has a Ph.D., i.e. a doctorate, e.g. from the U.S.A. or the U.K, a.k.a. Britain. The end');
    assert.deepEqual(phrases.map(wordTexts), [
        ['he', 'has', 'a', 'p', 'h', 'd'], ['that', 'is', 'a', 'doctorate'],
        ['for', 'example', 'from', 'the', 'u', 's', 'ay', 'or', 'the', 'u', 'k'],
        ['ay', 'k', 'ay', 'britain'], ['the', 'end']
    ]);

    // a.m. and p.m. are their own
    assert.deepEqual(textToPhrases('At 5 p.m. or a.m.').map(wordTexts), [['at', 'five', 'pee', 'em', 'or', 'ay', 'em']]);

    // "PhD" is "Ph.D."
    assert.deepEqual(textToPhrases('A PhD. A phd').map(wordTexts), [['a', 'p', 'h', 'd', 'a', 'p', 'h', 'd']]);
});


test('lexicon.textToPhrases, camel-cased words', () => {
    // A camel-cased word is its parts - at a capital after a lowercase letter, and at a capitalized part after capitals
    assert.deepEqual(textToPhrases('JavaScript and BareScript\'s iPhone, XMLHttpRequest.').map(wordTexts), [
        ['java', 'script', 'and', 'bare', 'script\'s', 'i', 'phone'], ['xml', 'http', 'request']
    ]);

    // Not a unit, PhD, a name with "Mc", or an acronym's -s
    assert.deepEqual(textToPhrases('At 5 kHz, McDonald and MacArthur, the CEOs and PhDs').map(wordTexts), [
        ['at', 'five', 'kilohertz'], ['mcdonald', 'and', 'mac', 'arthur'], ['the', 'ceos', 'and', 'phds']
    ]);
});


test('lexicon.textToPhrases, the G2P network', () => {
    const [phrase] = textToPhrases('Hello world');
    assert.deepEqual(wordTexts(phrase), ['hello', 'world']);
    assert.deepEqual(wordPhones(phrase), ['HH AH0 L OW1', 'W ER1 L D']);
    assert.equal(phrase.end, 'period');

    // Words no dictionary has, and a heteronym read from its context
    assert.deepEqual(wordPhones(textToPhrases('Queequeg')[0]), ['K W IY1 K W EH2 G']);
    assert.deepEqual(wordPhones(textToPhrases('I will read it.')[0])[2], 'R IY1 D');
    assert.deepEqual(wordPhones(textToPhrases('I read it yesterday.')[0])[1], 'R EH1 D');
});


test('lexicon.textToPhrases, function words', (context) => {
    unsetPronouncer(context);
    setPronouncer(miniPronouncer);
    const [phrase] = textToPhrases('have the box');

    // Function words are unaccented - their vowels' stress is reduced
    assert.deepEqual(wordPhones(phrase), ['HH AE0 V', 'DH AH0', 'B AA1 K S']);
});


test('lexicon.textToPhrases, phrase ends', () => {
    const phrases = textToPhrases('One, two; three: four. Is it? What is it? Who? Stop! Go');
    assert.deepEqual(phrases.map(wordTexts), [
        ['one'], ['two'], ['three'], ['four'], ['is', 'it'], ['what', 'is', 'it'], ['who'], ['stop'], ['go']
    ]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), [
        'comma', 'comma', 'comma', 'period', 'question', 'wh', 'wh', 'exclamation', 'period'
    ]);
});


test('lexicon.textToPhrases, parentheses', () => {
    // An aside's parentheses are comma breaks - before its opening and after its closing
    let phrases = textToPhrases('He left the room (quietly, as always) and closed the door.');
    assert.deepEqual(phrases.map(wordTexts), [
        ['he', 'left', 'the', 'room'], ['quietly'], ['as', 'always'], ['and', 'closed', 'the', 'door']
    ]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['comma', 'comma', 'comma', 'period']);

    // A punctuation mark right after a parenthesis ends the phrase (the parenthesis adds no break)
    phrases = textToPhrases('She was born (1818), lived (long); and died (old). Was it (really)? (Aside.) The end (truly)');
    assert.deepEqual(phrases.map(wordTexts), [
        ['she', 'was', 'born'], ['eighteen', 'eighteen'], ['lived'], ['long'], ['and', 'died'], ['old'], ['was', 'it'], ['really'],
        ['aside'], ['the', 'end'], ['truly']
    ]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), [
        'comma', 'comma', 'comma', 'comma', 'comma', 'period', 'comma', 'question', 'period', 'comma', 'period'
    ]);
});


test('lexicon.textToPhrases, empty phrases', () => {
    assert.deepEqual(textToPhrases(''), []);
    assert.deepEqual(textToPhrases('  ,.;!? -- '), []);
    const phrases = textToPhrases('...Well,, then!!');
    assert.deepEqual(phrases.map(wordTexts), [['well'], ['then']]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['comma', 'exclamation']);
});


test('lexicon.textToPhrases, period ends a word', () => {
    // A word with a period ends the phrase - the following period has no words
    const phrases = textToPhrases('The end. The rest');
    assert.deepEqual(phrases.map(wordTexts), [['the', 'end'], ['the', 'rest']]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['period', 'period']);
});


test('lexicon.textToPhrases, month and day abbreviations', () => {
    // With their period, the months and days are spelled out (without ending the phrase); without it, they're words
    const phrases = textToPhrases('On Mon. Nov. 5 and Fri. Feb. 2, mon ami, Aug. sat on the sun.');
    assert.deepEqual(phrases.map(wordTexts), [
        ['on', 'monday', 'november', 'five', 'and', 'friday', 'february', 'two'],
        ['mon', 'ami'],
        ['august', 'sat', 'on', 'the', 'sun']
    ]);
});


test('lexicon.textToPhrases, title abbreviations', () => {
    // With their period, the titles and the rest are spelled out (without ending the phrase); "No." before a number is
    // "number" - otherwise the word; "Gen." and "Ch." are words
    const phrases = textToPhrases('Rev. Smith, Esq., Capt. Hook, and Ms. Ames saw No. 5, Vol. 2, and Fig. 3 on Mt. Ida; I said no. ' +
        'No. Gen. Lee, Ch. 4, Col. Jr. Sr. Prof. Lt.');
    assert.deepEqual(phrases.map(wordTexts), [
        ['reverend', 'smith'], ['esquire'], ['captain', 'hook'], ['and', 'ms'], ['ames', 'saw', 'number', 'five'], ['volume', 'two'],
        ['and', 'figure', 'three', 'on', 'mount', 'ida'], ['i', 'said', 'no'], ['no'], ['gen'], ['lee'], ['ch'], ['four'],
        ['colonel', 'junior', 'senior', 'professor', 'lieutenant']
    ]);
    assert.deepEqual(textToPhrases('I said no.').map(wordTexts), [['i', 'said', 'no']]);
});


test('lexicon.textToPhrases, abbreviations', () => {
    // An abbreviation's period does not end the phrase
    const phrases = textToPhrases('Mr. and Mrs. Smith met Dr. Jones on St. Mark, vs. etc.');
    assert.deepEqual(phrases.map(wordTexts), [
        ['mister', 'and', 'missus', 'smith', 'met', 'doctor', 'jones', 'on', 'saint', 'mark'],
        ['versus', 'etcetera']
    ]);
    assert.deepEqual(phrases.map((phrase) => phrase.end), ['comma', 'period']);

    // Without a period too
    assert.deepEqual(wordTexts(textToPhrases('Dr Smith')[0]), ['doctor', 'smith']);
});


test('lexicon.textToPhrases, apostrophes', () => {
    // Curly apostrophes are straightened, leading and trailing apostrophes stripped
    const [phrase] = textToPhrases('Don’t the dogs\' bones');
    assert.deepEqual(wordTexts(phrase), ['don\'t', 'the', 'dogs', 'bones']);
    assert.deepEqual(wordPhones(phrase)[0], 'D OW1 N T');
});


test('lexicon.textToPhrases, object property names', () => {
    // Words that name an object's inherited properties are words, not abbreviations
    const [phrase] = textToPhrases('The constructor. Constructor tostring valueof');
    assert.deepEqual(wordTexts(phrase), ['the', 'constructor']);
    assert.deepEqual(wordTexts(textToPhrases('Constructor tostring valueof')[0]), ['constructor', 'tostring', 'valueof']);
    assert.deepEqual(wordTexts(textToPhrases('The c.o.n.s.t.r.u.c.t.o.r spelled')[0]),
        ['the', 'c', 'o', 'n', 's', 't', 'r', 'u', 'c', 't', 'o', 'r', 'spelled']);
});


test('lexicon.textToPhrases, accents', () => {
    // Accented letters lose their accents, and the ligatures read as English says them (Cæsar, Œdipus)
    const [phrase] = textToPhrases('Señor Amadís, ');
    assert.deepEqual(wordTexts(phrase), ['senor', 'amadis']);
    assert.deepEqual(wordPhones(phrase)[0], 'S IY2 N Y AO1 R');
    assert.deepEqual(wordTexts(textToPhrases('Œdipus Cæsar Straße in Łódź, Søren, ŋa')[0]),
        ['edipus', 'cesar', 'strase', 'in', 'lodz']);
});


test('lexicon.textToPhrases, numbers', () => {
    assert.deepEqual(wordTexts(textToPhrases('7 ships')[0]), ['seven', 'ships']);
    assert.deepEqual(wordTexts(textToPhrases('612')[0]), ['six', 'hundred', 'twelve']);
    assert.deepEqual(wordTexts(textToPhrases('3.14')[0]), ['three', 'point', 'one', 'four']);
    assert.deepEqual(wordTexts(textToPhrases('0.5')[0]), ['zero', 'point', 'five']);

    // A trailing period ends the phrase - it is not a decimal point
    const phrases = textToPhrases('It is 42. Yes');
    assert.deepEqual(phrases.map(wordTexts), [['it', 'is', 'forty', 'two'], ['yes']]);

    // A decimal fraction alone - its point isn't a sentence's end (a listener's report); money and a unit's number too
    assert.deepEqual(
        textToPhrases('It weighs .5 grams, up .5% - $.99, or $.5 million, cut .25 in. thick (.3). The end. .5 is half.').map(wordTexts),
        [
            ['it', 'weighs', 'point', 'five', 'grams'], ['up', 'point', 'five', 'percent', 'ninety', 'nine', 'cents'],
            ['or', 'point', 'five', 'million', 'dollars'], ['cut', 'point', 'two', 'five', 'inches', 'thick'], ['point', 'three'],
            ['the', 'end'], ['point', 'five', 'is', 'half']
        ]
    );
    assert.deepEqual(textToPhrases('It is 4..5 and a.5').map(wordTexts), [['it', 'is', 'four'], ['five', 'and', 'a'], ['five']]);
    assert.deepEqual(textToPhrases('It is .45').map(wordTexts), [['it', 'is', 'point', 'four', 'five']]);

    // A dotted number - a version's points and an address's dots aren't a sentence's ends (a listener's report)
    assert.deepEqual(
        textToPhrases('Version 1.2.3 shipped. It runs v2.0.12 at 192.168.1.1, not 10.0.0.1. Then 1.2.3.').map(wordTexts),
        [
            ['version', 'one', 'point', 'two', 'point', 'three', 'shipped'],
            ['it', 'runs', 'v', 'two', 'point', 'zero', 'point', 'twelve', 'at', 'one', 'nine', 'two', 'dot', 'one', 'six', 'eight', 'dot',
                'one', 'dot', 'one'],
            ['not', 'ten', 'dot', 'zero', 'dot', 'zero', 'dot', 'one'], ['then', 'one', 'point', 'two', 'point', 'three']
        ]
    );

    // A caliber is said as a number - two digits, three, three with a zero, and hundreds; without "caliber" a decimal
    assert.deepEqual(
        textToPhrases('He was pointing a .75 caliber recoilless at my sternum.').map(wordTexts),
        [['he', 'was', 'pointing', 'a', 'seventy', 'five', 'caliber', 'recoilless', 'at', 'my', 'sternum']]
    );
    assert.deepEqual(
        textToPhrases('A .357-caliber, a .308 calibre, .300 Caliber. A .22 rifle, .05 caliber').map(wordTexts),
        [
            ['a', 'three', 'fifty', 'seven', 'caliber'], ['a', 'three', 'oh', 'eight', 'calibre'], ['three', 'hundred', 'caliber'],
            ['a', 'point', 'two', 'two', 'rifle'], ['point', 'zero', 'five', 'caliber']
        ]
    );

    // Commas group thousands; a four-digit number is a year
    assert.deepEqual(wordTexts(textToPhrases('23,000,000 in 1972')[0]),
        ['twenty', 'three', 'million', 'in', 'nineteen', 'seventy', 'two']);
    assert.deepEqual(textToPhrases('1,2,3456').map(wordTexts), [['one'], ['two'], ['thirty', 'four', 'fifty', 'six']]);
    assert.deepEqual(textToPhrases('12,34567').map(wordTexts),
        [['twelve'], ['thirty', 'four', 'thousand', 'five', 'hundred', 'sixty', 'seven']]);

    // An ordinal's possessive
    assert.deepEqual(textToPhrases('The 8th\u2019s end, 21st\'s').map(wordTexts), [['the', 'eighth\'s', 'end'], ['twenty', 'first\'s']]);

    // Ordinals and plurals - not words (1st is not one saint)
    assert.deepEqual(textToPhrases('The 1st, 4th of the 1970s').map(wordTexts),
        [['the', 'first'], ['fourth', 'of', 'the', 'nineteen', 'seventies']]);
    assert.deepEqual(wordTexts(textToPhrases('4things 5stars')[0]), ['four', 'things', 'five', 'stars']);

    // Percentages, money (with its scale), and times (the colon isn't a phrase break)
    assert.deepEqual(wordTexts(textToPhrases('50% of $5 million')[0]), ['fifty', 'percent', 'of', 'five', 'million', 'dollars']);
    assert.deepEqual(wordTexts(textToPhrases('$5 millions')[0]), ['five', 'dollars', 'millions']);
    assert.deepEqual(textToPhrases('$135.0B, $5M. $2bn or $5million and $5 m').map(wordTexts), [
        ['one', 'hundred', 'thirty', 'five', 'point', 'zero', 'billion', 'dollars'], ['five', 'million', 'dollars'],
        ['two', 'billion', 'dollars', 'or', 'five', 'dollars', 'million', 'and', 'five', 'dollars', 'm']
    ]);
    assert.deepEqual(wordTexts(textToPhrases('At 10:30 or 6pm')[0]), ['at', 'ten', 'thirty', 'or', 'six', 'pee', 'em']);
    assert.deepEqual(textToPhrases('Psalm 119:105').map(wordTexts), [['psalm', 'one', 'hundred', 'nineteen'], ['one', 'hundred', 'five']]);

    // a.m. and p.m. - not the word am, and not inside a word
    assert.deepEqual(wordTexts(textToPhrases('In the a.m. I am')[0]), ['in', 'the', 'ay', 'em', 'i', 'am']);
    assert.deepEqual(wordTexts(textToPhrases('At 3 amps')[0]), ['at', 'three', 'amps']);
    assert.deepEqual(textToPhrases('The a.mile').map(wordTexts), [['the', 'a'], ['mile']]);
});


test('lexicon.textToPhrases, web names', () => {
    // A site's or a file's name - its dot isn't a sentence's end; a part without a vowel is its letters
    assert.deepEqual(
        textToPhrases('Visit example.com. Open config.json and index.html in src/main.js, then my_file2.txt.').map(wordTexts),
        [
            ['visit', 'example', 'dot', 'com'],
            [
                'open', 'config', 'dot', 'json', 'and', 'index', 'dot', 'h', 't', 'm', 'l', 'in', 's', 'r', 'c', 'slash', 'main', 'dot',
                'j', 's'
            ],
            ['then', 'my', 'underscore', 'file', 'two', 'dot', 't', 'x', 't']
        ]
    );
    assert.deepEqual(textToPhrases('Node.js and README.md').map(wordTexts), [['node', 'dot', 'j', 's', 'and', 'readme', 'dot', 'm', 'd']]);

    // An e-mail address and a web address - without its scheme, its query, or its last slash
    assert.deepEqual(
        textToPhrases('Email russ@jubilee.gov or see https://www.example.com/docs/ today.').map(wordTexts),
        [[
            'email', 'russ', 'at', 'jubilee', 'dot', 'gov', 'or', 'see', 'w', 'w', 'w', 'dot', 'example', 'dot', 'com', 'slash', 'docs',
            'today'
        ]]
    );

    // A path after a site's name, and a possessive's -s
    assert.deepEqual(
        textToPhrases('See www.example.org/ebooks/100 and example.com\'s page, not russ@jubilee.gov\'s.').map(wordTexts),
        [
            [
                'see', 'w', 'w', 'w', 'dot', 'example', 'dot', 'org', 'slash', 'ebooks', 'slash', 'one', 'zero', 'zero', 'and', 'example',
                'dot', 'com\'s', 'page'
            ],
            ['not', 'russ', 'at', 'jubilee', 'dot', 'gov\'s']
        ]
    );
    assert.deepEqual(textToPhrases('In Mc.Kelvie\'s Annals').map(wordTexts), [['in', 'mc'], ['kelvie\'s', 'annals']]);

    // Not a name - a sentence's period without its space, and an abbreviation's
    assert.deepEqual(
        textToPhrases('The end.The start. Mr.Smith left Prof.jones and Sen.Reid. See i.e. this at 5 p.m. in the U.S.A. now').map(wordTexts),
        [
            ['the', 'end'], ['the', 'start'], ['mister', 'smith', 'left', 'professor', 'jones', 'and', 'senator', 'reid'],
            ['see', 'that', 'is', 'this', 'at', 'five', 'pee', 'em', 'in', 'the', 'u', 's', 'ay', 'now']
        ]
    );
});


test('lexicon.webWords', () => {
    assert.deepEqual(webWords('example.com'), ['example', 'dot', 'com']);
    assert.deepEqual(webWords('Sub-Domain.Example.org'), ['sub', 'domain', 'dot', 'example', 'dot', 'org']);
    assert.deepEqual(webWords('archive2.tar.gz'), ['archive', 'two', 'dot', 'tar', 'dot', 'g', 'z']);
    assert.deepEqual(webWords('Example.com\'s'), ['example', 'dot', 'com\'s']);
    assert.deepEqual(webWords('photo1024.png'), ['photo', 'one', 'zero', 'two', 'four', 'dot', 'p', 'n', 'g']);
    assert.deepEqual(webWords('first.last@mail.example.com'), ['first', 'dot', 'last', 'at', 'mail', 'dot', 'example', 'dot', 'com']);

    // A web address - its scheme, its query, and its last slash unsaid; a port; an empty part
    assert.deepEqual(webWords('http://example.com'), ['example', 'dot', 'com']);
    assert.deepEqual(webWords('https://example.com/a//b/?q=1#top'), ['example', 'dot', 'com', 'slash', 'a', 'slash', 'slash', 'b']);
    assert.deepEqual(
        webWords('https://example.com:8080/x'),
        ['example', 'dot', 'com', 'colon', 'eight', 'zero', 'eight', 'zero', 'slash', 'x']
    );
});


test('lexicon.textToPhrases, telephone numbers', () => {
    assert.deepEqual(
        textToPhrases('Call 555-1234 or (775) 555-0142 before 5, or 1-800-555-0199, or 775-555-0142.').map(wordTexts),
        [
            ['call', 'five', 'five', 'five'], ['one', 'two', 'three', 'four', 'or', 'seven', 'seven', 'five'], ['five', 'five', 'five'],
            ['oh', 'one', 'four', 'two', 'before', 'five'], ['or', 'one'], ['eight', 'oh', 'oh'], ['five', 'five', 'five'],
            ['oh', 'one', 'nine', 'nine'], ['or', 'seven', 'seven', 'five'], ['five', 'five', 'five'], ['oh', 'one', 'four', 'two']
        ]
    );
});


test('lexicon.textToPhrases, telephone numbers and ranges', () => {
    assert.deepEqual(textToPhrases('555-0142').map(wordTexts), [['five', 'five', 'five'], ['oh', 'one', 'four', 'two']]);

    // A one before the area code; and after a range's word, a range
    assert.deepEqual(
        textToPhrases('Call +1 (862) 555-0188.').map(wordTexts),
        [['call', 'one'], ['eight', 'six', 'two'], ['five', 'five', 'five'], ['oh', 'one', 'eight', 'eight']]
    );
    assert.deepEqual(
        textToPhrases('Lines 863-1080, Vv. 873-1046, from 775-555-0142').map(wordTexts),
        [
            ['lines', 'eight', 'hundred', 'sixty', 'three', 'to', 'ten', 'eighty'], ['vv'],
            ['eight', 'hundred', 'seventy', 'three', 'to', 'ten', 'forty', 'six'], ['from', 'seven', 'seven', 'five'],
            ['five', 'five', 'five'], ['oh', 'one', 'four', 'two']
        ]
    );

    // A rising pair before a plural or a unit, or with a percent sign, is a range too - not a telephone number
    assert.deepEqual(
        textToPhrases(
            'Weighing 500-1000 pounds, 100-2000 people, 250-1000 km, 500-1000% more; call 555-1234 or 867-5309 today.'
        ).map(wordTexts),
        [
            ['weighing', 'five', 'hundred', 'to', 'one', 'thousand', 'pounds'], ['one', 'hundred', 'to', 'two', 'thousand', 'people'],
            ['two', 'hundred', 'fifty', 'to', 'one', 'thousand', 'kilometers'],
            ['five', 'hundred', 'to', 'one', 'thousand', 'percent', 'more'], ['call', 'five', 'five', 'five'],
            ['one', 'two', 'three', 'four', 'or', 'eight', 'six', 'seven'], ['five', 'three', 'oh', 'nine', 'today']
        ]
    );
});


test('lexicon.phoneWords', () => {
    assert.deepEqual(phoneWords('555-0142'), [['five', 'five', 'five'], ['oh', 'one', 'four', 'two']]);
    assert.deepEqual(phoneWords('+1 800-555-0199')[0], ['one']);
    assert.deepEqual(
        phoneWords('(775) 555-0142'),
        [['seven', 'seven', 'five'], ['five', 'five', 'five'], ['oh', 'one', 'four', 'two']]
    );
});


test('lexicon.textToPhrases, ranges, times, and ratios', () => {
    // A range - years, after a range's word, with a percent sign, or a rising pair before a plural or a unit
    assert.deepEqual(
        textToPhrases('In 1939-45 and 1914-1918, pages 12-15, from 9-5, 20-30% off, 5-10 minutes, 10-20 People, 5-6 ft. tall, 5-10 km.').
            map(wordTexts),
        [
            ['in', 'nineteen', 'thirty', 'nine', 'to', 'forty', 'five', 'and', 'nineteen', 'fourteen', 'to', 'nineteen', 'eighteen'],
            ['pages', 'twelve', 'to', 'fifteen'], ['from', 'nine', 'to', 'five'], ['twenty', 'to', 'thirty', 'percent', 'off'],
            ['five', 'to', 'ten', 'minutes'], ['ten', 'to', 'twenty', 'people'], ['five', 'to', 'six', 'feet', 'tall'],
            ['five', 'to', 'ten', 'kilometers']
        ]
    );

    // A score - a falling pair, a pair before a function word or a word in -ss, a pair alone; not three numbers or a decimal
    assert.deepEqual(
        textToPhrases('He scored 3-2 goals; they lost 14-21 as expected, 14-21 across town, 14-21. It was 1-2-3 and 5-10.5 then.').
            map(wordTexts),
        [
            ['he', 'scored', 'three', 'two', 'goals'], ['they', 'lost', 'fourteen', 'twenty', 'one', 'as', 'expected'],
            ['fourteen', 'twenty', 'one', 'across', 'town'], ['fourteen', 'twenty', 'one'],
            ['it', 'was', 'one', 'two', 'three', 'and', 'five', 'ten', 'point', 'five', 'then']
        ]
    );

    assert.deepEqual(textToPhrases('It ended 3-2').map(wordTexts), [['it', 'ended', 'three', 'two']]);
    assert.deepEqual(textToPhrases('Add 2-1/2 cups by 2026-12-16').map(wordTexts), [
        ['add', 'two', 'and', 'one', 'half', 'cups', 'by', 'twenty', 'twenty', 'six', 'twelve', 'sixteen']
    ]);

    assert.deepEqual(textToPhrases('3:1 odds; see John 3:5 and Genesis 1:1').map(wordTexts), [
        ['three', 'to', 'one', 'odds'], ['see', 'john', 'three', 'five', 'and', 'genesis', 'one', 'one']
    ]);

    // A number of times, a size, a ratio (not a time), and a number sign
    assert.deepEqual(
        textToPhrases('It was 3x faster on a 2x4. The ratio is 3:1 or 16:9 at 10:30, John 3:16, #1 of 100:1, Psalm 119:105.').
            map(wordTexts),
        [
            ['it', 'was', 'three', 'times', 'faster', 'on', 'a', 'two', 'by', 'four'],
            ['the', 'ratio', 'is', 'three', 'to', 'one', 'or', 'sixteen', 'to', 'nine', 'at', 'ten', 'thirty'],
            ['john', 'three', 'sixteen'],
            ['number', 'one', 'of', 'one', 'hundred', 'to', 'one'], ['psalm', 'one', 'hundred', 'nineteen'],
            ['one', 'hundred', 'five']
        ]
    );
});


test('lexicon.textToPhrases, titles', () => {
    // A title before a name - capitalized, with its period, before a capitalized word
    assert.deepEqual(
        textToPhrases('Sen. Reid met Gov. Sisolak, Rep. Lee, Sgt. Pepper, Cmdr. Data, and Supt. Chalmers.').map(wordTexts),
        [
            ['senator', 'reid', 'met', 'governor', 'sisolak'], ['representative', 'lee'], ['sergeant', 'pepper'], ['commander', 'data'],
            ['and', 'superintendent', 'chalmers']
        ]
    );
    assert.deepEqual(
        textToPhrases('One more rep. Then he stood. One more Rep. then. A Rep.').map(wordTexts),
        [['one', 'more', 'rep'], ['then', 'he', 'stood'], ['one', 'more', 'rep'], ['then'], ['a', 'rep']]
    );
});


test('lexicon.moneyWords', () => {
    // Dollars and cents
    assert.deepEqual(moneyWords('$1,234.56'),
        ['one', 'thousand', 'two', 'hundred', 'thirty', 'four', 'dollars', 'and', 'fifty', 'six', 'cents']);
    assert.deepEqual(moneyWords('$1.01'), ['one', 'dollar', 'and', 'one', 'cent']);
    assert.deepEqual(moneyWords(`$${'1'.repeat(16)}`), [...Array(16).fill('one'), 'dollars']);
    assert.deepEqual(moneyWords(`$${'2'.repeat(16)}.25`), [...Array(16).fill('two'), 'dollars', 'and', 'twenty', 'five', 'cents']);
    assert.deepEqual(moneyWords('$1.00'), ['one', 'dollar']);
    assert.deepEqual(moneyWords('$0.50'), ['fifty', 'cents']);
    assert.deepEqual(moneyWords('$.50'), ['fifty', 'cents']);
    assert.deepEqual(moneyWords('$.5'), ['point', 'five', 'dollars']);
    assert.deepEqual(moneyWords('$0.00'), ['zero', 'dollars']);

    // Whole amounts, decimals, and scales
    assert.deepEqual(moneyWords('$1'), ['one', 'dollar']);
    assert.deepEqual(moneyWords('$0'), ['zero', 'dollars']);
    assert.deepEqual(moneyWords('$1972'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'dollars']);
    assert.deepEqual(moneyWords('$1.5'), ['one', 'point', 'five', 'dollars']);
    assert.deepEqual(moneyWords('$1 million'), ['one', 'million', 'dollars']);
    assert.deepEqual(moneyWords('$2.75\nbillion'), ['two', 'point', 'seven', 'five', 'billion', 'dollars']);

    // Scales as a letter
    assert.deepEqual(moneyWords('$135.0b'), ['one', 'hundred', 'thirty', 'five', 'point', 'zero', 'billion', 'dollars']);
    assert.deepEqual(moneyWords('$1m'), ['one', 'million', 'dollars']);
    assert.deepEqual(moneyWords('$10k'), ['ten', 'thousand', 'dollars']);
    assert.deepEqual(moneyWords('$3bn'), ['three', 'billion', 'dollars']);
    assert.deepEqual(moneyWords('$1.25t'), ['one', 'point', 'two', 'five', 'trillion', 'dollars']);

    // Pounds and euros
    assert.deepEqual(moneyWords('£1.50'), ['one', 'pound', 'and', 'fifty', 'pence']);
    assert.deepEqual(moneyWords('£0.01'), ['one', 'penny']);
    assert.deepEqual(moneyWords('€20'), ['twenty', 'euros']);
});


test('lexicon.timeWords', () => {
    assert.deepEqual(timeWords('10:30'), ['ten', 'thirty']);
    assert.deepEqual(timeWords('10:05'), ['ten', 'oh', 'five']);
    assert.deepEqual(timeWords('12:00'), ['twelve', 'o\'clock']);
    assert.deepEqual(timeWords('14:00'), ['fourteen', 'hundred']);
    assert.deepEqual(timeWords('0:00'), ['zero', 'hundred']);

    // With a.m. or p.m.
    assert.deepEqual(timeWords('9:00 p.m.'), ['nine', 'pee', 'em']);
    assert.deepEqual(timeWords('10:30am'), ['ten', 'thirty', 'ay', 'em']);
    assert.deepEqual(timeWords('6pm'), ['six', 'pee', 'em']);
    assert.deepEqual(timeWords('7 a.m'), ['seven', 'ay', 'em']);
});


test('lexicon.simpleFractionWords', () => {
    // A fraction under 1 - plural past one; a fraction not under 1 its numbers
    assert.deepEqual(simpleFractionWords('1/2'), ['one', 'half']);
    assert.deepEqual(simpleFractionWords('1/3'), ['one', 'third']);
    assert.deepEqual(simpleFractionWords('2/3'), ['two', 'thirds']);
    assert.deepEqual(simpleFractionWords('3/4'), ['three', 'quarters']);
    assert.deepEqual(simpleFractionWords('3/8'), ['three', 'eighths']);
    assert.deepEqual(simpleFractionWords('7/16'), ['seven', 'sixteenths']);
    assert.deepEqual(simpleFractionWords('3/32'), ['three', 'thirty', 'seconds']);
    assert.deepEqual(simpleFractionWords('1/64'), ['one', 'sixty', 'fourth']);
    assert.deepEqual(simpleFractionWords('3/2'), ['three', 'two']);
    assert.deepEqual(simpleFractionWords('4/4'), ['four', 'four']);
});


test('lexicon.isUnit', () => {
    assert.equal(isUnit('ft'), true);
    assert.equal(isUnit('in'), true);
    assert.equal(isUnit('Tbsp'), true);
    assert.equal(isUnit('C'), true);
    assert.equal(isUnit('c'), true);
    assert.equal(isUnit('the'), false);
    assert.equal(isUnit(undefined), false);
});


test('lexicon.numberTokenWords', () => {
    // Four-digit numbers are years; with commas, or with leading zeros, numbers
    assert.deepEqual(numberTokenWords('1972'), ['nineteen', 'seventy', 'two']);
    assert.deepEqual(numberTokenWords('1,972'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two']);
    assert.deepEqual(numberTokenWords('0972'), ['nine', 'hundred', 'seventy', 'two']);
    assert.deepEqual(numberTokenWords('19720'), ['nineteen', 'thousand', 'seven', 'hundred', 'twenty']);
    assert.deepEqual(numberTokenWords('23,000,000'), ['twenty', 'three', 'million']);

    // Past 15 digits, digit by digit (leading zeros aside)
    assert.deepEqual(numberTokenWords('999,999,999,999,999').slice(0, 5), ['nine', 'hundred', 'ninety', 'nine', 'trillion']);
    assert.deepEqual(numberTokenWords('0001234567890123456'),
        ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'zero', 'one', 'two', 'three', 'four', 'five', 'six']);
    assert.equal(numberTokenWords('7'.repeat(400)).length, 400);
    assert.deepEqual(numberTokenWords('0'), ['zero']);

    // Decimals
    assert.deepEqual(numberTokenWords('3.14'), ['three', 'point', 'one', 'four']);
    assert.deepEqual(numberTokenWords('.75'), ['point', 'seven', 'five']);
    assert.deepEqual(numberTokenWords('.5%'), ['point', 'five', 'percent']);
    assert.deepEqual(numberTokenWords('1972.5'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'point', 'five']);

    // Ordinals
    assert.deepEqual(numberTokenWords('1st'), ['first']);
    assert.deepEqual(numberTokenWords('12th'), ['twelfth']);
    assert.deepEqual(numberTokenWords('22nd'), ['twenty', 'second']);
    assert.deepEqual(numberTokenWords('8th\'s'), ['eighth\'s']);
    assert.deepEqual(numberTokenWords('40th'), ['fortieth']);
    assert.deepEqual(numberTokenWords('1900th'), ['one', 'thousand', 'nine', 'hundredth']);

    // Plurals
    assert.deepEqual(numberTokenWords('1970s'), ['nineteen', 'seventies']);
    assert.deepEqual(numberTokenWords('1900s'), ['nineteen', 'hundreds']);
    assert.deepEqual(numberTokenWords('80\'s'), ['eighties']);
    assert.deepEqual(numberTokenWords('6s'), ['sixes']);

    // Percentages
    assert.deepEqual(numberTokenWords('50%'), ['fifty', 'percent']);
    assert.deepEqual(numberTokenWords('3.5%'), ['three', 'point', 'five', 'percent']);
    assert.deepEqual(numberTokenWords('1972%'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'percent']);
});


test('lexicon.dottedNumberWords', () => {
    // A version - its parts' numbers with "point" between
    assert.deepEqual(dottedNumberWords('1.2.3'), ['one', 'point', 'two', 'point', 'three']);
    assert.deepEqual(dottedNumberWords('2.0.12'), ['two', 'point', 'zero', 'point', 'twelve']);
    assert.deepEqual(dottedNumberWords('1.2.3.4.5'), ['one', 'point', 'two', 'point', 'three', 'point', 'four', 'point', 'five']);

    // A part of three digits or more, or with a leading zero, is its digits
    assert.deepEqual(
        dottedNumberWords('120.0.6099.71'),
        ['one', 'two', 'zero', 'point', 'zero', 'point', 'six', 'zero', 'nine', 'nine', 'point', 'seventy', 'one']
    );
    assert.deepEqual(dottedNumberWords('01.02.03'), ['zero', 'one', 'point', 'zero', 'two', 'point', 'zero', 'three']);

    // An address - four parts, none over 255 - with "dot" between
    assert.deepEqual(
        dottedNumberWords('192.168.1.1'),
        ['one', 'nine', 'two', 'dot', 'one', 'six', 'eight', 'dot', 'one', 'dot', 'one']
    );
    assert.deepEqual(
        dottedNumberWords('255.255.255.0'),
        ['two', 'five', 'five', 'dot', 'two', 'five', 'five', 'dot', 'two', 'five', 'five', 'dot', 'zero']
    );
    assert.deepEqual(dottedNumberWords('10.0.0.1'), ['ten', 'dot', 'zero', 'dot', 'zero', 'dot', 'one']);
    assert.deepEqual(
        dottedNumberWords('300.1.2.3'),
        ['three', 'zero', 'zero', 'point', 'one', 'point', 'two', 'point', 'three']
    );
});


test('lexicon.yearWords', () => {
    assert.deepEqual(yearWords(1972), ['nineteen', 'seventy', 'two']);
    assert.deepEqual(yearWords(1900), ['nineteen', 'hundred']);
    assert.deepEqual(yearWords(1905), ['nineteen', 'oh', 'five']);
    assert.deepEqual(yearWords(1066), ['ten', 'sixty', 'six']);
    assert.deepEqual(yearWords(2024), ['twenty', 'twenty', 'four']);

    // A millennium's first years are numbers
    assert.deepEqual(yearWords(2000), ['two', 'thousand']);
    assert.deepEqual(yearWords(2001), ['two', 'thousand', 'one']);
    assert.deepEqual(yearWords(1009), ['one', 'thousand', 'nine']);
});


test('lexicon.numberWords', () => {
    assert.deepEqual(numberWords(0), ['zero']);
    assert.deepEqual(numberWords(13), ['thirteen']);
    assert.deepEqual(numberWords(19), ['nineteen']);
    assert.deepEqual(numberWords(20), ['twenty']);
    assert.deepEqual(numberWords(40), ['forty']);
    assert.deepEqual(numberWords(99), ['ninety', 'nine']);
    assert.deepEqual(numberWords(100), ['one', 'hundred']);
    assert.deepEqual(numberWords(101), ['one', 'hundred', 'one']);
    assert.deepEqual(numberWords(1000), ['one', 'thousand']);
    assert.deepEqual(numberWords(2024), ['two', 'thousand', 'twenty', 'four']);
    assert.deepEqual(numberWords(1234567), [
        'one', 'million', 'two', 'hundred', 'thirty', 'four', 'thousand', 'five', 'hundred', 'sixty', 'seven'
    ]);
    assert.deepEqual(numberWords(3e9), ['three', 'billion']);
    assert.deepEqual(numberWords(12e9 + 5), ['twelve', 'billion', 'five']);
    assert.deepEqual(numberWords(4e12 + 2), ['four', 'trillion', 'two']);

    // Not a number
    assert.deepEqual(numberWords(NaN), []);
});


test('lexicon.whWords', () => {
    assert(whWords.has('what'));
    assert(whWords.has('how'));
    assert(!whWords.has('is'));
});
