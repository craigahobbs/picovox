// The text front end - normalization, tokenizing into phrases, and pronunciation. The pronouncer turns a word into
// ARPAbet phones with stress - the G2P network's (setPronouncer with lib/g2p.js's loadG2p): every word is pronounced by
// the network, with no dictionary at runtime (the voice model's training data is pronounced by it too - picovox_train/frontend.py).
// A possessive is its word as the network says it, with its -s (suffixedPhones - the front end's one pronunciation rule).


// The pronouncer
let pronouncer = null;


// Set the pronouncer - pronounce(word, reading) returns the word's ARPAbet phones with stress in a reading (0, the
// default); with ambiguous(word) and chooseReading(items, index) (lib/g2p.js loadG2p), the reading of an ambiguous
// word is chosen from its context (null unsets it)
export function setPronouncer(pronounce) {
    pronouncer = pronounce;
}


// Get the pronouncer - the one set
function getPronouncer() {
    if (pronouncer === null) {
        throw new Error('No pronouncer - call setPronouncer(pronounce) first');
    }
    return pronouncer;
}


// Function words - unaccented, with reduced stress
const functionWords = new Set([
    'a', 'an', 'the', 'of', 'to', 'in', 'on', 'at', 'for', 'and', 'but', 'or', 'nor', 'is', 'are', 'was', 'were', 'be',
    'been', 'am', 'it', 'its', 'that', 'this', 'with', 'as', 'by', 'from', 'i', 'you', 'he', 'she', 'we', 'they', 'me',
    'him', 'her', 'us', 'them', 'my', 'your', 'his', 'our', 'their', 'do', 'does', 'did', 'have', 'has', 'had', 'will',
    'would', 'can', 'could', 'shall', 'should', 'may', 'might', 'must', 'so', 'if', 'than', 'then', 'into', 'onto',
    'up', 'out', 'over', 'about', 'there', 'some', 'just'
]);


// A text's accented Latin letters without their accents - á as a, Ñ as N, and the ligatures as English says them
// (Cæsar, Œdipus; ß as s) - each letter one letter, so the text keeps its length (the front end's words are letters a
// to z)
const plainLetterMap = {'æ': 'e', 'Æ': 'E', 'œ': 'e', 'Œ': 'E', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'ß': 's'};
function plainLetters(text) {
    return text.replace(/[\u00c0-\u024f]/g, (char) => plainLetterMap[char] ?? char.normalize('NFD').replace(/[\u0300-\u036f]/g, ''));
}


// Question words - a question starting with one ends with a fall
export const whWords = new Set(['who', 'what', 'where', 'when', 'why', 'how', 'which', 'whose', 'whom']);


// The letters whose names aren't the words the pronouncer says for them alone ("a" is the article, "i" a function word) -
// an initial's ("A. Lincoln"), and a spelled word's letters
const letterWords = {'a': 'ay', 'i': 'eye'};


// A capital "A" within a sentence is the letter's name, not the article - after a word in its line, nothing but spaces
// between (not a sentence's, a quotation's, or a verse line's first word): a note ("held A minor", "in A Major"), "vitamin
// A", "from A to B" - but after a word in capitals it is a shout's article ("TELL US A STORY"), and before another
// capitalized word a title's ("A Tale of Two Cities"), unless that word is a note's (noteWords)
const letterBefore = /[A-Za-z0-9][ \t]+$/;
const letterBeforeChars = 8;
const noteWords = /^(?:minor|major|sharp|flat|natural)\.?$/i;


// The dotted abbreviations read as words ("i.e.", "e.g.") - any other is its letters' names ("a.k.a.", "U.S.A.", "Ph.D.")
const dottedWords = {'ie': ['that', 'is'], 'eg': ['for', 'example']};


// Abbreviations
const abbreviations = {'mr': 'mister', 'mrs': 'missus', 'dr': 'doctor', 'st': 'saint', 'vs': 'versus', 'etc': 'etcetera'};

// Abbreviations only with their period - the months and days ("mon" is also French, so "Mon." only; "mar", "sat",
// "sun", and "wed" are words, so they aren't abbreviations), and the titles and the rest that don't end a sentence
// (lib/sentences.js - but not "Ms.", which is also MS., a manuscript, or "Gen." and "Ch.", also Genesis and Christ
// Church); "No." before a number is "number"
const periodAbbreviations = {
    'jan': 'january', 'feb': 'february', 'apr': 'april', 'jun': 'june', 'jul': 'july', 'aug': 'august', 'sep': 'september',
    'sept': 'september', 'oct': 'october', 'nov': 'november', 'dec': 'december', 'mon': 'monday', 'tue': 'tuesday',
    'tues': 'tuesday', 'thu': 'thursday', 'thur': 'thursday', 'thurs': 'thursday', 'fri': 'friday',
    'prof': 'professor', 'capt': 'captain', 'col': 'colonel', 'lt': 'lieutenant', 'rev': 'reverend',
    'esq': 'esquire', 'jr': 'junior', 'sr': 'senior', 'mt': 'mount', 'vol': 'volume', 'fig': 'figure'
};

// The titles abbreviated before a name - capitalized, with their period, before a capitalized word ("Sen. Reid", "Gov.
// Sisolak" - not "one more rep. Then"; lib/sentences.js doesn't end a sentence there)
export const titleAbbreviations = {
    'Sen': 'senator', 'Gov': 'governor', 'Rep': 'representative', 'Sgt': 'sergeant', 'Cmdr': 'commander', 'Supt': 'superintendent'
};


// The units after a number, by their symbols as written (case matters - "MW", not "mW"; "g", not "G") - the unit's words,
// and its plural's (5 km as five kilometers, 1 km as one kilometer); "sq" and "cu" before one are "square" and "cubic"
const unitWords = {
    'km': ['kilometer', 'kilometers'], 'm': ['meter', 'meters'], 'cm': ['centimeter', 'centimeters'], 'mm': ['millimeter', 'millimeters'],
    'nm': ['nanometer', 'nanometers'], 'mi': ['mile', 'miles'], 'ft': ['foot', 'feet'],
    'yd': ['yard', 'yards'], 'cy': ['cubic yard', 'cubic yards'],
    'kg': ['kilogram', 'kilograms'], 'g': ['gram', 'grams'], 'mg': ['milligram', 'milligrams'], 'lb': ['pound', 'pounds'],
    'lbs': ['pounds', 'pounds'], 'oz': ['ounce', 'ounces'], 'ml': ['milliliter', 'milliliters'], 'mL': ['milliliter', 'milliliters'],
    'ha': ['hectare', 'hectares'], 'mph': ['mile per hour', 'miles per hour'], 'kW': ['kilowatt', 'kilowatts'],
    'MW': ['megawatt', 'megawatts'], 'GW': ['gigawatt', 'gigawatts'], 'Hz': ['hertz', 'hertz'], 'kHz': ['kilohertz', 'kilohertz'],
    'MHz': ['megahertz', 'megahertz'], 'GHz': ['gigahertz', 'gigahertz'], 'kPa': ['kilopascal', 'kilopascals'],
    'ppm': ['part per million', 'parts per million'], 'psi': ['pound per square inch', 'pounds per square inch'],
    'AU': ['astronomical unit', 'astronomical units'], 'KB': ['kilobyte', 'kilobytes'], 'kB': ['kilobyte', 'kilobytes'],
    'MB': ['megabyte', 'megabytes'], 'GB': ['gigabyte', 'gigabytes'], 'TB': ['terabyte', 'terabytes'],
    'tbsp': ['tablespoon', 'tablespoons'], 'Tbsp': ['tablespoon', 'tablespoons'], 'tsp': ['teaspoon', 'teaspoons']
};
const unitPrefixes = {'sq': 'square', 'cu': 'cubic'};

// "in" after a number is inches where it can't be the preposition - with its period ("1/4 in."), last in its phrase ("3 in",
// "(3 in)", but before a comma only before a number - "3 in, 4 in", not "1 in, 1 out"), or before a dimension ("3 in
// wide", "3 in x 4 in") - not "3 in the morning" or "1 in 10"
const inchWords = ['inch', 'inches'];
const inchesNext = /^(?:[.;:!?)×]|x|wide|long|tall|thick|deep)?$/;


// "C" or "c" after a number is cups, a recipe's measure, where it can't be another's symbol - after a simple fraction ("1/2 C
// butter", "1 1/2 c. sugar"), or after a whole number to 12 before a word that isn't a function word ("2 C flour" - not "20 C
// in the shade", "180 C", or "1.5 C warmer")
const cupWords = ['cup', 'cups'];
const cupsNumber = /^(?:[1-9]|1[0-2])$/;

// The kitchen's measures - a fraction of one is read plainly ("1/2 C butter" as one half cup butter, "1/4 tsp" as one quarter
// teaspoon - not "of a")
const kitchenUnits = new Set(['cup', 'tablespoon', 'teaspoon']);


// Whether a word is a unit's symbol after a number ("5 ft. tall" - its period doesn't end the sentence)
export function isUnit(word) {
    return Object.hasOwn(unitWords, word) || word === 'in' || word === 'C' || word === 'c';
}

// A simple fraction's denominators (1/2, 3/4, 5/8, 7/16) - their words, the singular's (not "9/11" or "24/7")
const fractionDenominators = {
    '2': 'half', '3': 'third', '4': 'quarter', '8': 'eighth', '16': 'sixteenth', '32': 'thirty second', '64': 'sixty fourth'
};

// The units written with a slash or a power, anywhere (km/h, m/s, km2, m³) - the lengths, the times, and the powers
const unitLengths = {'km': 'kilometer', 'm': 'meter', 'cm': 'centimeter', 'mm': 'millimeter', 'mi': 'mile', 'ft': 'foot'};
const unitTimes = {'h': 'hour', 'hr': 'hour', 's': 'second', 'min': 'minute'};
const unitPowers = {'2': 'square', '²': 'square', '3': 'cubic', '³': 'cubic'};

// The symbols read as words - a minus sign before a number too
const symbolWords = {
    '&': ['and'], '+': ['plus'], '=': ['equals'], '×': ['times'], '±': ['plus', 'or', 'minus'], '≈': ['approximately'],
    '<': ['less', 'than'], '>': ['greater', 'than'], '~': ['about'], '−': ['minus'], '-': ['minus'], '#': ['number']
};


// A web name's marks read as words - a file's or a site's name ("config.json", "example.com"), an e-mail address, a web
// address
const webMarks = {'.': 'dot', '/': 'slash', '@': 'at', '_': 'underscore', ':': 'colon'};


// A unit's plural - its last word's ("foot" as "feet")
function unitPlural(unit) {
    return unit === 'foot' ? 'feet' : `${unit}s`;
}


// Number words
const ones = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
    'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];


// Spell an integer in words
export function numberWords(value) {
    if (value < 20) {
        return [ones[value]];
    }
    if (value < 100) {
        return value % 10 === 0 ? [tens[Math.floor(value / 10)]] : [tens[Math.floor(value / 10)], ones[value % 10]];
    }
    for (const [size, name] of [[1e12, 'trillion'], [1e9, 'billion'], [1e6, 'million'], [1e3, 'thousand'], [100, 'hundred']]) {
        if (value >= size) {
            const rest = value % size;
            return [...numberWords(Math.floor(value / size)), name, ...(rest === 0 ? [] : numberWords(rest))];
        }
    }
    return [];
}


// Spell a year in words - by its hundreds (1972 as nineteen seventy-two, 1900 as nineteen hundred, 1905 as nineteen oh
// five), but a millennium's first years as a number (2000, 2001 as two thousand one)
export function yearWords(value) {
    const hundreds = Math.floor(value / 100);
    const rest = value % 100;
    if (hundreds % 10 === 0 && rest < 10) {
        return numberWords(value);
    }
    return [...numberWords(hundreds), ...(rest === 0 ? ['hundred'] : (rest < 10 ? ['oh', ones[rest]] : numberWords(rest)))];
}


// A number word as an ordinal (twenty as twentieth) or a plural (twenty as twenties)
const ordinalWords = {
    'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', 'eight': 'eighth', 'nine': 'ninth', 'twelve': 'twelfth'
};
function ordinalWord(word) {
    return ordinalWords[word] ?? (word.endsWith('y') ? `${word.slice(0, -1)}ieth` : `${word}th`);
}
function pluralWord(word) {
    return word.endsWith('y') ? `${word.slice(0, -1)}ies` : (word === 'six' ? 'sixes' : `${word}s`);
}


// Digits in words, digit by digit
function digitWords(digits) {
    return [...digits].map((digit) => ones[Number(digit)]);
}


// An integer's digits (commas grouping its thousands or not) in words - digit by digit past 15 digits (a number that
// long isn't read as one, and is past a double's exact integers)
function integerWords(digits) {
    const plain = digits.replace(/,/g, '').replace(/^0+(?=\d)/, '');
    return plain.length > 15 ? digitWords(plain) : numberWords(Number(plain));
}


// A decimal's fraction in words - digit by digit after the point
function fractionWords(fraction) {
    return ['point', ...digitWords(fraction)];
}


// A caliber's words - its decimal fraction of an inch as it is said: .45 as forty-five, .357 as three fifty-seven, .308
// as three oh eight, and .300 as three hundred
function caliberWords(fraction) {
    const rest = fraction.slice(1);
    if (fraction.length === 2 || rest === '00') {
        return numberWords(Number(fraction));
    }
    return [ones[Number(fraction[0])], ...(rest[0] === '0' ? ['oh', ones[Number(rest)]] : numberWords(Number(rest)))];
}


// A simple fraction's words - 1/2 as one half, 3/4 as three quarters, 5/8 as five eighths; a fraction not under 1 ("3/2",
// "4/4") its numbers
export function simpleFractionWords(token) {
    const [numerator, denominator] = token.split('/').map(Number);
    if (numerator >= denominator) {
        return [...numberWords(numerator), ...numberWords(denominator)];
    }
    const words = [...numberWords(numerator), ...fractionDenominators[denominator].split(' ')];
    if (numerator !== 1) {
        words.push(`${words.pop()}s`);
    }
    return words;
}


// A number token's words - its digits (commas grouping its thousands) in words (integerWords), a four-digit number as a
// year, a decimal's fraction digit by digit (".75" - no digits before the point - as point seven five), a percentage,
// and an ordinal (1st, 22nd, the 8th's) or a plural (1970s, 70's) as its last word's
export function numberTokenWords(token) {
    const [, digits, fraction, suffix] = token.match(/^([\d,]*)(?:\.(\d+))?(\D*)$/);
    const plural = suffix === 's' || suffix === '\'s';
    const isYear = /^[1-9]\d{3}$/.test(digits) && fraction === undefined && (suffix === '' || plural);
    const words = isYear ? yearWords(Number(digits)) : (digits === '' ? [] : integerWords(digits));
    if (fraction !== undefined) {
        words.push(...fractionWords(fraction));
    }
    if (suffix === '%') {
        words.push('percent');
    } else if (plural) {
        words.push(pluralWord(words.pop()));
    } else if (suffix !== '') {
        words.push(ordinalWord(words.pop()) + suffix.slice(2));
    }
    return words;
}


// A part of a dotted number or a web name in words - one or two digits its number, a longer one (or one with a leading
// zero) its digits
function partWords(part) {
    return part.length > 2 || part.startsWith('0') ? digitWords(part) : numberWords(Number(part));
}


// A dotted number's words - a version's parts with "point" between them (1.2.3 as one point two point three, 2.0.12 as
// two point zero point twelve), an address's with "dot" (four parts, none over 255 - 192.168.1.1 as one nine two dot one
// six eight dot one dot one); a part of one or two digits is its number, a longer one (or one with a leading zero) its
// digits
export function dottedNumberWords(token) {
    const parts = token.split('.');
    const separator = parts.length === 4 && parts.every((part) => part.length <= 3 && Number(part) <= 255) ? 'dot' : 'point';
    return parts.flatMap((part) => [separator, ...partWords(part)]).slice(1);
}


// A web name's words - a file's or a site's name, an e-mail address, or a web address as it is said: its marks as words
// ("example.com" as example dot com, "russ@jubilee.gov" as russ at jubilee dot gov, "src/main.js" as s r c slash main
// dot j s), a part without a vowel its letters' names ("www", "html"), its digits a number or digits (partWords), a
// hyphen a word's break; a web address without its scheme ("https://"), its query, or its last slash; a possessive's -s
// is its last word's ("example.com's" as example dot com's)
export function webWords(token) {
    const lower = token.toLowerCase();
    const possessive = lower.endsWith('\'s') ? '\'s' : '';
    const name = lower.slice(0, lower.length - possessive.length).replace(/^https?:\/\//, '').replace(/[?#].*$/, '').replace(/\/$/, '');
    const runs = name.match(/[a-z]+|\d+|[./@_:]/g).map((run) => (Object.hasOwn(webMarks, run) ? webMarks[run] : run));
    const words = runs.flatMap((run) => (/^\d/.test(run) ? partWords(run) : (/[aeiouy]/.test(run) ? [run] : [...run])));
    return [...words.slice(0, -1), words.at(-1) + possessive];
}


// A telephone number's digit groups in words - digit by digit, a zero as "oh" ("(775) 555-0142" as seven seven five, five
// five five, oh one four two; "+1 (775) 555-0142" and "1-800-555-0199" - a one first)
export function phoneWords(token) {
    return token.match(/\d+/g).map((group) => [...group].map((digit) => (digit === '0' ? 'oh' : ones[Number(digit)])));
}


// The currencies' words - the unit, its plural, the hundredth, its plural
const currencies = {
    '$': ['dollar', 'dollars', 'cent', 'cents'], '£': ['pound', 'pounds', 'penny', 'pence'], '€': ['euro', 'euros', 'cent', 'cents']
};


// The scales written as a letter after an amount of money ($5M, $135.0B, $10k, $3bn)
const scaleLetters = {'k': 'thousand', 'm': 'million', 'b': 'billion', 'bn': 'billion', 't': 'trillion'};


// An amount of money's words - $1,234.56 as one thousand two hundred thirty-four dollars and fifty-six cents, $0.50 as
// fifty cents ("$.50" too), $1.5 as one point five dollars, and $5 million (or $5M) as five million dollars
export function moneyWords(token) {
    const [, symbol, dollars, fraction, scaleWord, scaleLetter] = token.match(/^(\D)([\d,]*)(?:\.(\d+))?(?:\s+([a-z]+)|([a-z]+))?$/);
    const digits = dollars === '' ? '0' : dollars;
    const scale = scaleWord ?? scaleLetters[scaleLetter];
    const [unit, units, hundredth, hundredths] = currencies[symbol];
    const value = Number(digits.replace(/,/g, ''));
    if (fraction?.length === 2 && scale === undefined) {
        const cents = Number(fraction);
        const words = value === 0 && cents !== 0 ? [] : [...integerWords(digits), value === 1 ? unit : units];
        if (cents !== 0) {
            words.push(...(words.length === 0 ? [] : ['and']), ...numberWords(cents), cents === 1 ? hundredth : hundredths);
        }
        return words;
    }
    const words = dollars === '' ? [] : integerWords(digits);
    if (fraction !== undefined) {
        words.push(...fractionWords(fraction));
    }
    if (scale !== undefined) {
        words.push(scale);
    }
    words.push(value === 1 && fraction === undefined && scale === undefined ? unit : units);
    return words;
}


// The letters of a.m. and p.m. as words
const meridiemWords = {'a': ['ay', 'em'], 'p': ['pee', 'em']};


// A time's words - 10:30 as ten thirty, 10:05 as ten oh five, 10:00 as ten o'clock (14:00 as fourteen hundred), and
// with a.m. or p.m. (10:00 p.m. and 10pm as ten pee em)
export function timeWords(token) {
    const [, hours, minutes, meridiem] = token.match(/^(\d+)(?::(\d+))?[ \t]*(?:([ap])\.?m\.?)?$/);
    const words = numberWords(Number(hours));
    if (minutes !== undefined && Number(minutes) !== 0) {
        words.push(...(Number(minutes) < 10 ? ['oh', ones[Number(minutes)]] : numberWords(Number(minutes))));
    } else if (meridiem === undefined) {
        words.push(Number(hours) >= 1 && Number(hours) <= 12 ? 'o\'clock' : 'hundred');
    }
    return meridiem === undefined ? words : [...words, ...meridiemWords[meridiem]];
}


// The context marks of the phrase ends - a phrase end's item in a text's items (the G2P's context network reads them)
const phraseMarks = {'comma': ',', 'period': '.', 'question': '?', 'exclamation': '!'};


// The text's tokens - a web name (a web address, an e-mail address, or a file's or a site's name - "example.com",
// "src/main.js": two letters or more, then its parts, the last of letters - then a path's, and a possessive's -s), a.m.
// or p.m., a dotted abbreviation (letters with their periods - "i.e.", "U.S.A." - and "Ph.D." or "PhD"), a unit with a
// slash or a power (km/h, m2), degrees (°, °C, °F), a word, a time (10:30, 10:30 a.m., 10pm), a ratio (3:1, 16:9 - its
// second number one digit; after a capitalized word, a chapter and its verse), an amount of money (with its scale - $5
// million, $5M), a simple fraction, a telephone number (555-0142, (775) 555-0142, 1-800-555-0199, +1 (775) 555-0142),
// two numbers with a hyphen (a range or a score - 5-10, 1939-45, 3-2; with a percent sign), a number of times or a
// size (3x, 2x4), a dotted number (a version or an address - 1.2.3, 192.168.1.1), a number (its thousands grouped by
// commas or not; with a decimal fraction, a percent sign, or an ordinal or plural suffix; a decimal fraction alone -
// ".75", not after a letter, a digit, or a period: its point isn't a sentence's end), a symbol read as a word (&, +,
// =, ×, ±, ≈; <, >, and ~ before a number, and # - "#1"; a minus sign before a number - a hyphen only after a space or
// an opening parenthesis), or a punctuation mark (a parenthesis too) (matched without case - a word's capitals tell an
// initial and a word in capitals)
const digitsPattern = String.raw`(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)`;
const meridiemPattern = String.raw`[ap]\.?m\.?(?![a-z])`;
const phonePattern = String.raw`(?:(?:\+?1[- ])?(?:\(\d{3}\)[ \t]?|\d{3}-))?\d{3}-\d{4}`;
const webTokens = [
    String.raw`https?:\/\/[a-z0-9][^\s<>"]*[a-z0-9\/]`,
    String.raw`[a-z0-9][a-z0-9._+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:'s)?(?![a-z0-9'])`,
    String.raw`[a-z][a-z0-9_-]+(?:[.\/][a-z0-9_-]+)*\.[a-z]{2,}(?:\/[a-z0-9_-]+(?:\.[a-z0-9_-]+)*)*(?:'s)?(?![a-z0-9@'])`
];
const plainTokens = [
    String.raw`[ap]\.m\.?(?![a-z])`,
    String.raw`(?:(?:[a-z]\.)+[a-z]|ph\.?d)\.?(?![a-z])`,
    String.raw`(?:km|mi|cm|mm|ft|m)(?:\/(?:hr|h|s|min)|[23²³])(?![a-z0-9])`,
    String.raw`°(?:[ \t]?[cf](?![a-z]))?`,
    String.raw`[a-z][a-z']*\.?`,
    String.raw`\d{1,2}(?::\d{2}(?!\d)(?:[ \t]*${meridiemPattern})?|[ \t]*${meridiemPattern})`,
    String.raw`(?<![\d:.])\d{1,3}:\d(?![\d:])`,
    String.raw`[$£€](?:${digitsPattern}(?:\.\d+)?|\.\d+)(?:(?:[ \t\r\n]+(?:thousand|million|billion|trillion)|bn|[kmbt])(?![a-z]))?`,
    String.raw`(?<![\d/.])\d{1,2}\/(?:2|3|4|8|16|32|64)(?![\d/])`,
    String.raw`(?<![\d-])${phonePattern}(?![\d%-])`,
    String.raw`(?<![\d.,\/-])\d+-\d+(?![\d\/-]|[.,]\d)%?(?![a-z])`,
    String.raw`(?<![\d.,])\d+x\d*(?![a-z0-9])`,
    String.raw`\d+(?:\.\d+){2,}`,
    String.raw`${digitsPattern}(?:\.\d+%?|%|(?:(?:st|nd|rd|th)(?:'s)?|'?s)(?![a-z]))?`,
    String.raw`(?<![a-z\d.])\.\d+%?`,
    String.raw`[&+=×±≈]|[<>~](?=[ \t]?\d)|#(?=\d)|−(?=\d)|(?<![^ \t\r\n(])-(?=\d)`,
    '[.,;:!?()]'
];
const tokenPattern = new RegExp([...webTokens, ...plainTokens].join('|'), 'gi');
const plainTokenPattern = new RegExp(plainTokens.join('|'), 'gi');
const webTokenPattern = new RegExp(`^(?:${webTokens.join('|')})$`, 'i');
const phoneTokenPattern = new RegExp(`^${phonePattern}$`);


// The words before two numbers with a hyphen that make them a range ("pages 12-15" as twelve to fifteen, "from 9-5" -
// and not a telephone number: "lines 863-1080"), and the words after a rising pair - a plural or a measure ("5-10
// minutes", "20-30 people"; not a function word, or a word in -ss: "won 14-21 across")
const rangeBefore = new Set(['pages', 'pp', 'ages', 'aged', 'chapters', 'verses', 'vv', 'lines', 'years', 'from']);
const rangeAfter = /^(?:[a-z]{2,}[^s]s|people|men|women|children|feet|percent)$/;


// A token's words - a camel-cased word's parts ("JavaScript" as "Java" and "Script", "iPhone" as "i" and "Phone", "XMLHttp"
// as "XML" and "Http"), but not a unit's ("kHz"), "PhD", or a name with "Mc" ("McDonald"), and an acronym's -s ("CEOs")
// isn't a part
const camelPattern = /(?<=[a-z])(?<!^Mc)(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})/;
function camelWords(token) {
    return Object.hasOwn(unitWords, token.replace(/\.$/, '')) || /^ph\.?d/i.test(token) ? [token] : token.split(camelPattern);
}


// A matched token's tokens - a web name whole (but a match that isn't a name - a sentence's period without its space,
// "the end.The", or an abbreviation's, "Mr.Smith" - as its plain tokens), else a camel-cased word's parts
function matchTokens(token) {
    if (!webTokenPattern.test(token)) {
        return camelWords(token);
    }
    const [first] = token.split('.');
    const isName = /[:@]/.test(token) || !(/\.[A-Z]/.test(token) || Object.hasOwn(abbreviations, first.toLowerCase()) ||
        Object.hasOwn(periodAbbreviations, first.toLowerCase()) || Object.hasOwn(titleAbbreviations, first));
    return isName ? [token] : [...token.matchAll(plainTokenPattern)].flatMap((match) => camelWords(match[0]));
}


// Whether the token "I." at index is the pronoun, not an initial - after a lowercase word and not before an initial
// ("said I.", not "met I. M. Pei" - as lib/sentences.js ends a sentence)
function isPronoun(casedTokens, index) {
    return /^[a-z]/.test(casedTokens[index - 1] ?? '') && !/^[A-Z]\./.test(casedTokens[index + 1] ?? '');
}


// The words of a unit with a slash or a power, as written - "km/h" as kilometers per hour, "m2" as square meters (the
// plural, but after the number 1); null if it isn't written as a unit is (its letters in capitals - "M2")
function compoundUnitWords(cased, singular) {
    const [, length, time, power] = cased.match(/^([a-z]+)(?:\/([a-z]+)|(.))$/) ?? [];
    if (length === undefined) {
        return null;
    }
    const lengthWord = singular ? unitLengths[length] : unitPlural(unitLengths[length]);
    return time === undefined ? [unitPowers[power], lengthWord] : [lengthWord, 'per', unitTimes[time]];
}


// A word's phones with its -s - a possessive's or a contraction's ("Gabe's", "it's"), a spelled word's ("CEOs", "IBM's"):
// IH0 Z after a sibilant, S after another voiceless consonant, else Z (English's rule, exact - so a possessive is said
// as its word is, whatever the word)
const sibilantPhones = new Set(['S', 'Z', 'SH', 'ZH', 'CH', 'JH']);
const voicelessPhones = new Set(['P', 'T', 'K', 'F', 'TH']);
function suffixedPhones(phones) {
    const last = phones[phones.length - 1];
    return [...phones, ...(sibilantPhones.has(last) ? ['IH0', 'Z'] : [voicelessPhones.has(last) ? 'S' : 'Z'])];
}


// A possessive's word - "gabe's" as "gabe" (a word of two letters or more; "polish's*" as "polish*" - a context item's
// mark stays); the item itself if it isn't one
function possessiveWord(item) {
    return item.replace(/^(.*[a-z]{2})'s(\*?)$/, '$1$2');
}


// A spelled word's phones - its letters' names
function spelledPhones(pronounce, stem) {
    return [...stem].flatMap((letter) => pronounce(letterWords[letter] ?? letter));
}


// Tokenize text into phrases - [{words: [{text, phones: [{ph, stress}]}], end}]
// The phrase end is 'comma' (a comma, semicolon, or colon), 'period', 'exclamation', 'question' (yes/no), or 'wh' (a
// question-word question). A parenthesis - opening or closing an aside - is a comma's break, unless a punctuation mark
// right after it ends the phrase ("(1818)." ends with a period). A word the pronouncer finds ambiguous (the G2P network's ambiguity head -
// pronounce.ambiguous) takes the reading its context network chooses from the text's items (pronounce.chooseReading).
// An initial - a capital letter with its period ("Dr. A. B. Jones"; not the pronoun - isPronoun) - is its letter's name
// and doesn't end a phrase, nor does a dotted abbreviation ("the U.S. economy", "i.e."); a capital "A" within a sentence
// is its letter's name too ("held A minor", "vitamin A" - not a title's article: letterBefore); and a word in capitals the
// pronouncer finds spelled (the G2P network's spelled head - pronounce.spelled: "AI", "TOC" - not "NOT" or "NASA") is its
// letters' names - with its -s ("CEOs", "IBM's": the head is asked of the capitals) - asked as a word alone
// among lowercase words ("the US government"), or as one beside words in capitals that are read ("LEAVE US ALONE" - its
// neighbors in the phrase, both if it has two: not "the US NATO allies"). A unit after a number is
// its words ("5 km" as five kilometers, "93,000 sq mi", "20 °C" as twenty degrees celsius; "km/h" and "km2" anywhere; a
// recipe's "1/2 C butter" as one half cup butter).
export function textToPhrases(text) {
    const pronounce = getPronouncer();
    const source = plainLetters(text).replace(/[‘’]/g, '\'');
    const casedTokens = [];
    const afterWord = new Set();
    for (const match of source.matchAll(tokenPattern)) {
        // (the tokens "A" after a word in their line - the letter, or a title's article)
        if (match[0] === 'A' && letterBefore.test(source.slice(Math.max(0, match.index - letterBeforeChars), match.index))) {
            afterWord.add(casedTokens.length);
        }
        casedTokens.push(...matchTokens(match[0]));
    }
    const tokens = casedTokens.map((token) => token.toLowerCase());

    // The text's items - its words, and its phrase ends ({end}, only after a word - a parenthesis's break gives way to a
    // punctuation mark right after it) - and the items that are words in capitals (their capitals - the word without
    // its -s; '' for a capital letter alone - "A", "I")
    const items = [];
    const capitals = new Map();
    const titled = new Set();
    let parenthesisEnd = false;
    const endPhrase = (end, parenthesis = false) => {
        if (items.length !== 0 && typeof items[items.length - 1] === 'string') {
            items.push({end});
            parenthesisEnd = parenthesis;
        } else if (parenthesisEnd && !parenthesis) {
            items[items.length - 1] = {end};
            parenthesisEnd = false;
        }
    };
    const addWord = (word) => {
        items.push(word.replace(/^'+|'+$/g, ''));
    };

    // Whether the token at index is a number - a unit's ("5 km", "1 1/2 in"; with "sq" or "cu" between, "5 sq mi") - and
    // whether it is 1; and whether a unit's number is a fraction under 1 alone ("1/4 in." as one quarter of an inch)
    const isFraction = (index) => /^\d+\/\d+$/.test(tokens[index] ?? '');
    const isRangeWord = (index) => rangeBefore.has((tokens[index] ?? '').replace(/\.$/, ''));
    const isRange = (index) => {
        // (two numbers with a hyphen are a range between years, after a range's word, or in a rising pair with a
        // percent sign or before a plural or a unit)
        const [, low, high, percent] = tokens[index].match(/^(\d+)-(\d+)(%?)$/);
        const next = (casedTokens[index + 1] ?? '').replace(/\.$/, '');
        const isYears = /^[12]\d{3}$/.test(low) && (high.length === 2 || /^[12]\d{3}$/.test(high));
        return isYears || isRangeWord(index - 1) || (Number(low) < Number(high) && (percent !== '' ||
            Object.hasOwn(unitWords, next) || (rangeAfter.test(next.toLowerCase()) && !functionWords.has(next.toLowerCase()))));
    };
    const isNumber = (index) => /^(?:\d[\d,]*(?:\.\d+)?|\.\d+|\d+-\d+)$/.test(tokens[index] ?? '') || isFraction(index);
    const numberIndex = (index) => (Object.hasOwn(unitPrefixes, casedTokens[index - 1] ?? '') ? index - 2 : index - 1);
    const afterNumber = (index) => isNumber(numberIndex(index));
    const isOne = (index) => tokens[numberIndex(index)] === '1';
    const isPart = (index) => {
        const [numerator, denominator] = tokens[index].split('/').map(Number);
        return isFraction(index) && !isNumber(index - 1) && numerator < denominator;
    };
    for (const [index, token] of tokens.entries()) {
        if (webTokenPattern.test(token)) {
            webWords(token).forEach(addWord);
        } else if (/^\d+:\d$/.test(token)) {
            // (a ratio - "3:1" as three to one; after a capitalized word, a chapter and its verse - "John 3:5")
            const [first, second] = token.split(':');
            const isVerse = /^[A-Z][a-z]/.test(casedTokens[index - 1] ?? '');
            [...integerWords(first), ...(isVerse ? [] : ['to']), ...integerWords(second)].forEach(addWord);
        } else if (phoneTokenPattern.test(token) && !(token.length === 8 && isRange(index))) {
            for (const [groupIndex, group] of phoneWords(token).entries()) {
                if (groupIndex !== 0) {
                    endPhrase('comma');
                }
                group.forEach(addWord);
            }
        } else if (/^\d+-\d/.test(token)) {
            // (two numbers with a hyphen - a range's "to" between them, else a score's numbers)
            const [low, high] = token.split('-');
            [...numberTokenWords(low), ...(isRange(index) ? ['to'] : []), ...numberTokenWords(high)].forEach(addWord);
        } else if (/^\d+x/.test(token)) {
            // (a number of times - "3x faster" as three times faster - or a size - "2x4" as two by four)
            const [first, second] = token.split('x');
            [...numberTokenWords(first), ...(second === '' ? ['times'] : ['by', ...numberTokenWords(second)])].forEach(addWord);
        } else if (/^\d+(?::|[ \t]*[ap])/.test(token)) {
            timeWords(token).forEach(addWord);
        } else if (isFraction(index)) {
            if (isNumber(index - 1)) {
                addWord('and');
            }
            simpleFractionWords(token).forEach(addWord);
        } else if (/^\.[1-9]\d{1,2}$/.test(token) && /^calib(?:er|re)\.?$/.test(tokens[index + 1] ?? '')) {
            // (a caliber - ".45 caliber", ".357-caliber")
            caliberWords(token.slice(1)).forEach(addWord);
        } else if (/^\d+(?:\.\d+){2,}$/.test(token)) {
            dottedNumberWords(token).forEach(addWord);
        } else if (/^\.?\d/.test(token)) {
            numberTokenWords(token).forEach(addWord);
        } else if (/^[$£€]/.test(token)) {
            moneyWords(token).forEach(addWord);
        } else if (/^[ap]\.m/.test(token)) {
            meridiemWords[token[0]].forEach(addWord);
        } else if (/^(?:(?:[a-z]\.)+[a-z]|ph\.?d)\.?$/.test(token)) {
            const letters = token.replace(/\./g, '');
            const spelled = [...letters].map((letter) => letterWords[letter] ?? letter);
            (Object.hasOwn(dottedWords, letters) ? dottedWords[letters] : spelled).forEach(addWord);
        } else if (token.startsWith('°')) {
            addWord(isOne(index) ? 'degree' : 'degrees');
            if (token.length > 1) {
                addWord(token.endsWith('c') ? 'celsius' : 'fahrenheit');
            }
        } else if (Object.hasOwn(symbolWords, token)) {
            symbolWords[token].forEach(addWord);
        } else if (/^[a-z]+[/23²³]/.test(token)) {
            const words = compoundUnitWords(casedTokens[index], isOne(index));
            if (words !== null) {
                words.forEach(addWord);
            } else {
                // (not a unit - "M2": its letters as a word, and its number)
                const [, letters, digit] = token.match(/^([a-z]+)\/?(.*)$/);
                addWord(letters);
                const rest = /^\d$/.test(digit) ? numberWords(Number(digit)) : [digit];
                rest.filter((word) => /^[a-z]/.test(word)).forEach(addWord);
            }
        } else if (/^[a-z]/.test(token)) {
            const bare = token.replace(/\.$/, '');
            const casedBare = casedTokens[index].replace(/\.$/, '');
            const inches = casedBare === 'in' && (token === 'in.' || inchesNext.test(tokens[index + 1] ?? '') ||
                (tokens[index + 1] === ',' && /^\d/.test(tokens[index + 2] ?? '')));
            const cups = (casedBare === 'C' || casedBare === 'c') && (isFraction(index - 1) || (cupsNumber.test(tokens[index - 1] ?? '') &&
                /^[a-z]/.test(tokens[index + 1] ?? '') && !functionWords.has(tokens[index + 1].replace(/\.$/, ''))));
            if (((Object.hasOwn(unitWords, casedBare) || inches) && afterNumber(index)) || cups) {
                // (a fraction's unit - "1/4 in." as one quarter of an inch, "1/2 sq mi" as one half of a square mile; a
                // kitchen measure's, plainly - "1/2 C" as one half cup)
                const [unit, units] = inches ? inchWords : (cups ? cupWords : unitWords[casedBare]);
                const isPartOf = isPart(numberIndex(index));
                if (isPartOf && numberIndex(index) === index - 1 && !kitchenUnits.has(unit)) {
                    addWord('of');
                    addWord(/^[aeiou]/.test(unit) ? 'an' : 'a');
                }
                (isPartOf || isOne(index) ? unit : units).split(' ').forEach(addWord);
                if (token.endsWith('.') && !/^[a-z]/.test(casedTokens[index + 1] ?? '')) {
                    endPhrase('period');
                }
            } else if (Object.hasOwn(unitPrefixes, casedBare) && isNumber(index - 1) &&
                Object.hasOwn(unitWords, (casedTokens[index + 1] ?? '').replace(/\.$/, ''))) {
                if (isPart(index - 1)) {
                    addWord('of');
                    addWord('a');
                }
                addWord(unitPrefixes[casedBare]);
            } else if (token.endsWith('.') && Object.hasOwn(titleAbbreviations, casedBare) && /^[A-Z]/.test(casedTokens[index + 1] ?? '')) {
                addWord(titleAbbreviations[casedBare]);
            } else if (Object.hasOwn(abbreviations, bare)) {
                addWord(abbreviations[bare]);
            } else if (token.endsWith('.') && Object.hasOwn(periodAbbreviations, bare)) {
                addWord(periodAbbreviations[bare]);
            } else if (token === 'no.' && /^\d/.test(tokens[index + 1] ?? '')) {
                addWord('number');
            } else if (/^[A-Z]\.$/.test(casedTokens[index]) && !(bare === 'i' && isPronoun(casedTokens, index))) {
                addWord(letterWords[bare] ?? bare);
            } else if (afterWord.has(index) && !/^[A-Z]{2}/.test(casedTokens[index - 1]) &&
                (noteWords.test(tokens[index + 1] ?? '') || !/^[A-Z]/.test(casedTokens[index + 1] ?? ''))) {
                capitals.set(items.length, '');
                addWord(letterWords.a);
            } else {
                const capital = casedTokens[index].match(/^([A-Z]{2,})(?:'?s)?\.?$/);
                if (capital !== null) {
                    capitals.set(items.length, capital[1].toLowerCase());
                } else if (/^[A-Z]\.?$/.test(casedTokens[index])) {
                    capitals.set(items.length, '');
                } else if (/^[A-Z][a-z]/.test(casedTokens[index])) {
                    titled.add(items.length);
                }
                addWord(bare);
                if (token.endsWith('.')) {
                    endPhrase('period');
                }
            }
        } else if (token === '?') {
            endPhrase('question');
        } else if (token === '!') {
            endPhrase('exclamation');
        } else if (token === '.') {
            endPhrase('period');
        } else if (token === '(' || token === ')') {
            endPhrase('comma', true);
        } else {
            endPhrase('comma');
        }
    }
    endPhrase('period');

    // The words in capitals beside words in capitals that are read - a word's neighbors in its phrase (one, or both; a
    // capital letter alone - "A", "I" - is neither): "LEAVE US ALONE", "NOT US", and "TELL US A STORY", not "the US FDA",
    // "the US NATO allies", or "A US senator"
    const isRead = (index) => capitals.has(index) && pronounce.spelled?.(capitals.get(index), true) !== true;
    const isWord = (index) => typeof items[index] === 'string' && capitals.get(index) !== '';
    const besideCapitals = new Set([...capitals.keys()].filter((index) => {
        const neighbors = [index - 1, index + 1].filter(isWord);
        return capitals.get(index) !== '' && neighbors.length !== 0 && neighbors.every(isRead);
    }));

    // The phrases - each word pronounced (in the reading its context chooses, if ambiguous; a spelled word in capitals as
    // its letters' names)
    // (a capitalized word not first in its sentence - not first, nor after a sentence's end - is marked: "He spoke
    // Polish" as "polish*")
    const isMarked = (index) => titled.has(index) && index > 0 &&
        (typeof items[index - 1] === 'string' || items[index - 1].end === 'comma');
    const context = items.map((item, index) => {
        if (typeof item !== 'string') {
            return phraseMarks[item.end];
        }
        return isMarked(index) ? `${item}*` : item;
    });
    const phrases = [];
    let words = [];
    for (const [index, item] of items.entries()) {
        if (typeof item !== 'string') {
            const isQuestion = item.end === 'question';
            phrases.push({words, 'end': isQuestion && whWords.has(words[0].text) ? 'wh' : item.end});
            words = [];
            continue;
        }
        // (a possessive is its word, in the reading its context chooses, with its -s - a spelled word's -s too: "CEOs",
        // "IBM's")
        const stem = capitals.get(index);
        const spelled = Boolean(stem) && pronounce.spelled?.(stem, besideCapitals.has(index)) === true;
        const word = spelled ? stem : possessiveWord(item);
        let reading = 0;
        if (!spelled && pronounce.ambiguous?.(word)) {
            const wordContext = word === item ? context
                : [...context.slice(0, index), possessiveWord(context[index]), ...context.slice(index + 1)];
            reading = pronounce.chooseReading(wordContext, index);
        }
        const plainPhones = spelled ? spelledPhones(pronounce, stem) : pronounce(word, reading);
        const wordPhones = word === item ? plainPhones : suffixedPhones(plainPhones);
        const phones = wordPhones.map((phone) => {
            const match = phone.match(/^([A-Z]+)(\d)?$/);
            return {'ph': match[1], 'stress': match[2] === undefined ? null : Number(match[2])};
        });
        if (functionWords.has(item) && !spelled) {
            for (const phone of phones) {
                if (phone.stress !== null) {
                    phone.stress = 0;
                }
            }
        }
        words.push({'text': item, phones});
    }
    return phrases;
}
