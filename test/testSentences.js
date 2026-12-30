// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

import {quoteSpans, speechText, splitSentences} from '../lib/sentences.js';
import {strict as assert} from 'node:assert';
import test from 'node:test';


// The sentences' texts and paragraph starts
function sentenceTexts(text) {
    return splitSentences(text).map((sentence) => [sentence.text, sentence.paragraphStart]);
}


test('splitSentences', () => {
    const text = '  Call me Ishmael.  Some years ago - never mind how long!\nIt was?  Yes.\n\n  \nA new paragraph.';
    assert.deepEqual(splitSentences(text), [
        {'index': 0, 'start': 2, 'end': 18, 'text': 'Call me Ishmael.', 'paragraphStart': true},
        {'index': 1, 'start': 20, 'end': 57, 'text': 'Some years ago - never mind how long!', 'paragraphStart': false},
        {'index': 2, 'start': 58, 'end': 65, 'text': 'It was?', 'paragraphStart': false},
        {'index': 3, 'start': 67, 'end': 71, 'text': 'Yes.', 'paragraphStart': false},
        {'index': 4, 'start': 76, 'end': 92, 'text': 'A new paragraph.', 'paragraphStart': true}
    ]);
    assert.equal(text.slice(20, 57), 'Some years ago - never mind how long!');
    assert.equal(text.slice(76, 92), 'A new paragraph.');
});


test('splitSentences, empty', () => {
    assert.deepEqual(splitSentences(''), []);
    assert.deepEqual(splitSentences(' ... -- !\n\n?'), []);

    // A paragraph with no letters or digits doesn't start the next sentence's paragraph twice
    assert.deepEqual(sentenceTexts('One.\n\n***\n\nTwo.'), [['One.', true], ['Two.', true]]);
});


test('splitSentences, closing quotes and brackets', () => {
    assert.deepEqual(sentenceTexts('"Stop!" She ran. (It was late.) \u201cWhy?\u201d \u2018Yes.\u2019 Go...'), [
        ['"Stop!"', true], ['She ran.', false], ['(It was late.)', false], ['\u201cWhy?\u201d', false], ['\u2018Yes.\u2019', false],
        ['Go...', false]
    ]);
});


test('splitSentences, attributions and run-ons', () => {
    // A lowercase word after "!" or "?" continues the sentence - a quotation's attribution, an exclamation's run-on
    assert.deepEqual(sentenceTexts('"Help!" he screamed. \u201cWhere?\u201d\nasked \u00e9mile. Alas! poor Yorick. Why? because.'), [
        ['"Help!" he screamed.', true], ['\u201cWhere?\u201d asked \u00e9mile.', false], ['Alas! poor Yorick.', false],
        ['Why? because.', false]
    ]);

    // A quotation's closing period too ('"No." he said'), but not a period alone, and not across a paragraph break
    assert.deepEqual(sentenceTexts('"No." he said. \u2018Go.\u2019 she said. It was 5. then 6. "Stop!"\n\nhe cried.'), [
        ['"No." he said.', true], ['\u2018Go.\u2019 she said.', false], ['It was 5.', false], ['then 6.', false], ['"Stop!"', false],
        ['he cried.', true]
    ]);
});


test('splitSentences, not sentence ends', () => {
    // A period inside a word or number, abbreviations, and initials
    assert.deepEqual(sentenceTexts('It cost 3.50 at example.com today. Mr. Smith and Dr. Jones met J. R. Tolkien. no. 5 vs. 6.'), [
        ['It cost 3.50 at example.com today.', true], ['Mr. Smith and Dr. Jones met J. R. Tolkien.', false], ['no. 5 vs. 6.', false]
    ]);

    // A title before a name doesn't end a sentence - capitalized, before a capitalized word
    assert.deepEqual(sentenceTexts('Sen. Reid met Gov. Sisolak. One more rep. Then he stood. He met the Gov. yesterday.'), [
        ['Sen. Reid met Gov. Sisolak.', true], ['One more rep.', false], ['Then he stood.', false], ['He met the Gov.', false],
        ['yesterday.', false]
    ]);

    // "No." is an abbreviation only before a number
    assert.deepEqual(sentenceTexts('"No." He left. I said no. Then No. 7 came.'), [
        ['"No."', true], ['He left.', false], ['I said no.', false], ['Then No. 7 came.', false]
    ]);

    // An abbreviation is case-insensitive; a lone lowercase letter ends a sentence
    assert.deepEqual(sentenceTexts('See VOL. 2. Plan a. Then b.'), [['See VOL. 2.', true], ['Plan a.', false], ['Then b.', false]]);

    // A unit's period after a number ends a sentence only before a word that isn't lowercase
    assert.deepEqual(sentenceTexts('It is 5 ft. tall and 1/4 in. wide. It is 5 ft. Then 3 in. No 3 in. or so. In. it'), [
        ['It is 5 ft. tall and 1/4 in. wide.', true], ['It is 5 ft.', false], ['Then 3 in.', false], ['No 3 in. or so.', false],
        ['In.', false], ['it', false]
    ]);
    assert.deepEqual(sentenceTexts('Cream 1/2 c. butter with 1 C. sugar. Add 2 C. Then stir.'), [
        ['Cream 1/2 c. butter with 1 C. sugar.', true], ['Add 2 C.', false], ['Then stir.', false]
    ]);

    // a.m. and p.m. end a sentence only before a word that isn't lowercase
    assert.deepEqual(sentenceTexts('At 5 p.m. on Monday we met. At 9 a.m. Then 6 P.M. sharp. Go.'), [
        ['At 5 p.m. on Monday we met.', true], ['At 9 a.m.', false], ['Then 6 P.M. sharp.', false], ['Go.', false]
    ]);
    assert.deepEqual(sentenceTexts('At 6 P.M. Then we left at 7 A.M. on the dot.'), [
        ['At 6 P.M.', true], ['Then we left at 7 A.M. on the dot.', false]
    ]);

    // A dotted abbreviation in lowercase too - but "i.e.", "e.g.", and "a.k.a." never end a sentence
    assert.deepEqual(
        sentenceTexts('He has a Ph.D. from MIT, i.e. a doctorate, e.g. Physics, a.k.a. Bob. At 60 r.p.m. it hums. ' +
            'It ran at 60 r.p.m. Then it stopped.'),
        [
            ['He has a Ph.D. from MIT, i.e. a doctorate, e.g. Physics, a.k.a. Bob.', true], ['At 60 r.p.m. it hums.', false],
            ['It ran at 60 r.p.m.', false], ['Then it stopped.', false]
        ]
    );
});


test('splitSentences, initials', () => {
    // An initial's period ends a sentence before a word that starts one - not before a name
    const text = 'He lives in the U.S. The law changed. The U.S. Army met John F. Kennedy. Plan B. "We left." Henry V. In 1415';
    assert.deepEqual(sentenceTexts(text), [
        ['He lives in the U.S.', true], ['The law changed.', false], ['The U.S. Army met John F. Kennedy.', false], ['Plan B.', false],
        ['"We left."', false], ['Henry V.', false], ['In 1415', false]
    ]);

    // "I." after a lowercase word is the pronoun, and ends its sentence - unless an initial is next
    assert.deepEqual(sentenceTexts('"So do I," said I. Asimov left. Then I met I. M. Pei. Mr. I. Asimov came.'), [
        ['"So do I," said I.', true], ['Asimov left.', false], ['Then I met I. M. Pei.', false], ['Mr. I. Asimov came.', false]
    ]);
});


test('splitSentences, a numeral\'s period', () => {
    // A Roman numeral's period, as old books print it, doesn't end a sentence before a lowercase word in its paragraph
    assert.deepEqual(sentenceTexts('Louis XVIII. was king. So was Louis XVI. He died.\n\nXIV.\n\nin which\n\nI saw DC. it rained.'), [
        ['Louis XVIII. was king.', true], ['So was Louis XVI.', false], ['He died.', false], ['XIV.', true], ['in which', true],
        ['I saw DC.', true], ['it rained.', false]
    ]);

    // A list's does
    assert.deepEqual(sentenceTexts('XVIII. it is not thine. II. the whale'), [
        ['XVIII.', true], ['it is not thine.', false], ['II.', false], ['the whale', false]
    ]);
});


test('splitSentences, long sentences', () => {
    // A sentence longer than 200 characters is split at a semicolon or a colon followed by a space
    const long = `${'word '.repeat(45)}end; ${'more '.repeat(10)}done: last;tight; and the rest.`;
    assert.deepEqual(splitSentences(long).map((sentence) => sentence.text), [
        `${'word '.repeat(45)}end;`,
        `${'more '.repeat(10)}done: last;tight; and the rest.`
    ]);

    // Short sentences aren't split
    assert.deepEqual(sentenceTexts('One; two: three.'), [['One; two: three.', true]]);

    // A semicolon at the end of the text
    assert.deepEqual(splitSentences(`${'word '.repeat(45)}end;`).map((sentence) => sentence.text), [`${'word '.repeat(45)}end;`]);
});


test('splitSentences, whitespace', () => {
    // Runs of whitespace become single spaces; a blank line with spaces or a carriage return is a paragraph break
    assert.deepEqual(sentenceTexts('One\n  two\tthree.\r\n \t\r\nFour.'), [['One two three.', true], ['Four.', true]]);
    assert.deepEqual(sentenceTexts(`One.\n${' '.repeat(60)}\nTwo.\nThree.`), [['One.', true], ['Two.', true], ['Three.', false]]);
    assert.deepEqual(sentenceTexts('No end'), [['No end', true]]);
});


test('quoteSpans', () => {
    // Each sentence's quoted and unquoted spans, the quotations numbered
    const spans = (text) => quoteSpans(splitSentences(text)).map((sentence) => sentence.map((span) => [span.text, span.quotation]));
    assert.deepEqual(spans('\u201cMy dear,\u201d said his lady, \u201chave you heard?\u201d'), [
        [['\u201cMy dear,\u201d', 0], ['said his lady,', null], ['\u201chave you heard?\u201d', 1]]
    ]);

    // Straight quotation marks - opening after a space, closing before one or punctuation; a quotation ending its sentence
    assert.deepEqual(spans('"Who is there?" she asked. Nobody answered.'), [[['"Who is there?"', 0], ['she asked.', null]],
        [['Nobody answered.', null]]]);
    assert.deepEqual(spans('He said "go" and left.'), [[['He said', null], ['"go"', 0], ['and left.', null]]]);
    assert.deepEqual(spans('A "b"c d.'), [[['A', null], ['"b"', 0], ['c d.', null]]]);

    // A quotation across sentences, and a speech left open in its paragraph continuing in the next one's opening quotation
    assert.deepEqual(spans('\u201cI am going. It is late.\n\n\u201cAnd I am staying,\u201d she said.'), [
        [['\u201cI am going.', 0]], [['It is late.', 0]], [['\u201cAnd I am staying,\u201d', 0], ['she said.', null]]
    ]);

    // A paragraph whose first quotation mark closes one starts inside it - curly or straight
    assert.deepEqual(spans('He began: \u201cIt was dark.\n\nAnd cold,\u201d he said.'), [
        [['He began:', null], ['\u201cIt was dark.', 0]], [['And cold,\u201d', 1], ['he said.', null]]
    ]);
    assert.deepEqual(spans('He began: "It was dark.\n\nAnd cold," he said.'), [
        [['He began:', null], ['"It was dark.', 0]], [['And cold,"', 1], ['he said.', null]]
    ]);

    // Single quotation marks aren't quotations; no sentences, no spans
    assert.deepEqual(spans('It\u2019s \u2018single\u2019 quoted.'), [[['It\u2019s \u2018single\u2019 quoted.', null]]]);
    assert.deepEqual(quoteSpans([]), []);
    assert.deepEqual(quoteSpans(splitSentences('\u201c')), []);
});


test('speechText', () => {
    // Invisible formatting characters are removed, thin and no-break spaces are spaces
    assert.equal(speechText('in\u00advisi\u200bble\u2060\ufeff'), 'invisible');
    assert.equal(speechText('a\u00a0b\u2009c\u200ad\u202fe'), 'a b c d e');

    // Dashes are pauses (an en dash between numbers is "to"), ellipses are periods
    assert.equal(speechText('It was \u2014 so to speak \u2014 late\u2013ish'), 'It was, so to speak, late, ish');
    assert.equal(speechText('In 1812\u201315, pages 3 \u2013 7; 1990\u20142000'), 'In 1812 to 15, pages 3 to 7; 1990, 2000');

    // A hyphen with spaces around it and a double hyphen are dashes - not a word's hyphen, or a minus sign
    assert.equal(speechText('The page - its text -- and more--all of it'), 'The page, its text, and more, all of it');
    assert.equal(speechText('A well-known -5 degrees, x -1 and - 2'), 'A well-known -5 degrees, x -1 and, 2');
    assert.equal(speechText('Wait\u2026 what?'), 'Wait... what?');

    // Roman-numeral headings are numbers
    assert.equal(speechText('Chapter IV. The End'), 'Chapter 4. The End');
    assert.equal(speechText('BOOK XLII and Stave MCMXCIX'), 'BOOK 42 and Stave 1999');
    assert.equal(speechText('XIV.'), '14.');
    assert.equal(speechText('I am here.'), 'I am here.');
    assert.equal(speechText('Chapter Ten'), 'Chapter Ten');

    // Other Roman numerals of two or more letters are numbers - not the pronoun I, the abbreviations, the word MIX, or
    // letters that aren't a numeral
    assert.equal(speechText('World War II, Rocky III, and Super Bowl XL'), 'World War 2, Rocky 3, and Super Bowl 40');
    assert.equal(speechText('In MDCCCXCII.'), 'In 1892.');
    assert.equal(speechText('Pages XII\u2013XIV'), 'Pages 12 to 14');
    assert.equal(speechText('I saw DC, CD, MM, and MIX.'), 'I saw DC, CD, MM, and MIX.');
    assert.equal(speechText('MI, DI, MV, DV, but LV and CII'), 'MI, DI, MV, DV, but 55 and 102');
    assert.equal(speechText('His CV, the CLI, CI, DVI, MCI, and an MX record'), 'His CV, the CLI, CI, DVI, MCI, and an MX record');
    assert.equal(speechText('Chapter CI'), 'Chapter 101');
    assert.equal(speechText('IIII, XM, VIVID, Civil, and ii'), 'IIII, XM, VIVID, Civil, and ii');

    // World War I is one, not the pronoun
    assert.equal(speechText('World War I, WORLD WAR I, and War I'), 'World War 1, WORLD WAR 1, and War I');
});


test('speechText, a ruler\'s numeral', () => {
    // An ordinal - after a ruler's name, or a title and any name
    assert.equal(speechText('Henry VIII, LOUIS XIV, and John Paul II'), 'Henry the 8th, LOUIS the 14th, and John Paul the 2nd');
    assert.equal(speechText('Edward III\'s son, John XXIII, John XXI'), 'Edward the 3rd\'s son, John the 23rd, John the 21st');
    assert.equal(speechText('Henry the VIII and Pius XII'), 'Henry the 8th and Pius the 12th');
    assert.equal(speechText('King Haakon VII and Queen Maria Theresa II'), 'King Haakon the 7th and Queen Maria Theresa the 2nd');
    assert.equal(speechText('Haakon VII, Henry, VIII'), 'Haakon 7, Henry, 8');

    // One letter - V or X, but an initial; and I where it isn't the pronoun
    assert.equal(speechText('Henry V won. "It was Charles X."'), 'Henry the 5th won. "It was Charles the 10th."');
    assert.equal(speechText('Malcolm X, Charles X-rayed it, Robert C'), 'Malcolm X, Charles X-rayed it, Robert C');
    assert.equal(speechText('George V. Higgins'), 'George V. Higgins');
    assert.equal(speechText('Charles I of England, and Francis I\u2019s'), 'Charles the 1st of England, and Francis the 1st\u2019s');
    assert.equal(speechText('George I, who succeeded James I.'), 'George the 1st, who succeeded James the 1st.');
    assert.equal(speechText('The Henry I knew was William I. Smith'), 'The Henry I knew was William I. Smith');
    assert.equal(speechText('George I\u2014the king\u2014and Henry V--his son'), 'George the 1st, the king, and Henry the 5th, his son');
    assert.equal(speechText('Henri II, Napoléon III, and Joseph II'), 'Henri the 2nd, Napoléon the 3rd, and Joseph the 2nd');
});


test('speechText, a numeral\'s period', () => {
    // As old books print it - it isn't the sentence's end before a comma, a semicolon, a colon, or a lowercase word
    assert.equal(speechText('Charles X., in 1829; Louis XVIII. was king.'), 'Charles the 10th, in 1829; Louis the 18th was king.');
    assert.equal(speechText('Charles I. of England, James I.; James V. and Henry VIII.'),
        'Charles the 1st of England, James the 1st; James the 5th and Henry the 8th.');
    assert.equal(speechText('Volume II., Chapter IV.; page XII. and so on'), 'Volume 2, Chapter 4; page 12 and so on');
    assert.equal(speechText('Part VI. is short; his CV., the CLI. was'), 'Part 6 is short; his CV., the CLI. was');
    assert.equal(speechText('II.\u2014The Dancing Men; III. the whale'), '2., The Dancing Men; 3. the whale');
    assert.equal(speechText('CHAPTER I.--THE INVITATION'), 'CHAPTER 1., THE INVITATION');
});


test('speechText, IV and XL', () => {
    // The letters after an article or a possessive, and before what an IV is - a number elsewhere
    assert.equal(speechText('She was on an IV drip; the IV beeped.'), 'She was on an IV drip; the IV beeped.');
    assert.equal(speechText('IV fluids, by IV, and an XL shirt, size XL'), 'IV fluids, by IV, and an XL shirt, size XL');
    assert.equal(speechText('Parts III and IV, stage IV cancer, and the IV Corps'), 'Parts 3 and 4, stage 4 cancer, and the 4 Corps');
});
