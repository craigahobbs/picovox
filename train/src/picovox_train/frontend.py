# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

"""
The network's input tokens - the vocabulary (vocab.json) and a Python port of the text front end,
lib/lexicon.js textToPhrases, so training data is tokenized exactly as the app tokenizes at inference
(lib/tokens.js with the G2P network; the parity check - tests/test_frontend.py - checks that the two agree).

A token sequence is:

    <bos>  phones of word 1  _  phones of word 2  ...  <phrase end>  phones ...  <phrase end>

- <bos> - the start (it carries the leading silence's duration)
- phones - ARPAbet with lexical stress on the vowels (AH0, AH1, AH2, ...; consonants have none), as textToPhrases
  gives them - every word pronounced by the app's G2P network (lib/models/g2pModel.js, run by g2pmodel.py exactly
  as lib/g2p.js runs it - no dictionary), function words' vowels reduced to stress 0
- _ - a word boundary inside a phrase (it carries any pause between the words - usually none)
- <comma>, <period>, <question>, <wh>, <exclamation> - the phrase ends textToPhrases gives (comma for , ; : - wh for a
  question starting with a question word); each carries the pause after its phrase, and the last one the trailing
  silence

    python -m picovox_train.frontend vocab                 # write vocab.json
"""

import json
import os
import re
import sys
import unicodedata

from . import g2pmodel


VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vocab.json')

# The ARPAbet phones - the vowels carry stress 0, 1, or 2
VOWELS = ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW']
CONSONANTS = ['B', 'CH', 'D', 'DH', 'F', 'G', 'HH', 'JH', 'K', 'L', 'M', 'N', 'NG', 'P', 'R', 'S', 'SH', 'T', 'TH',
              'V', 'W', 'Y', 'Z', 'ZH']


# A phone (or phones) without stress
def base(phone):
    return re.sub(r'\d', '', phone)


# The special tokens - padding, unknown, start, word boundary, and the phrase ends (textToPhrases' phrase 'end' values)
PAD, UNK, BOS, WORD = '<pad>', '<unk>', '<bos>', '_'
PHRASE_ENDS = {'comma': '<comma>', 'period': '<period>', 'question': '<question>', 'wh': '<wh>',
               'exclamation': '<exclamation>'}
SPECIALS = [PAD, UNK, BOS, WORD] + list(PHRASE_ENDS.values())
BOUNDARIES = set([BOS, WORD] + list(PHRASE_ENDS.values()))


# The vocabulary - the token names, their id the index
def vocabulary():
    return SPECIALS + CONSONANTS + [f'{vowel}{stress}' for vowel in VOWELS for stress in range(3)]


# Write vocab.json (or path)
def write_vocab(path=None):
    tokens = vocabulary()
    vocab = {
        'version': 1,
        'description': 'The neural-network input tokens - the id of a token is its index in "tokens". Made by '
                       'picovox_train/frontend.py from lib/lexicon.js textToPhrases: <bos>, then each phrase\'s words\' phones '
                       '(ARPAbet, vowels with stress) separated by "_", then its phrase-end token.',
        'tokens': tokens,
        'pad': tokens.index(PAD),
        'unk': tokens.index(UNK),
        'bos': tokens.index(BOS),
        'word': tokens.index(WORD),
        'phraseEnds': {end: tokens.index(token) for end, token in PHRASE_ENDS.items()},
        'vowels': VOWELS,
        'consonants': CONSONANTS
    }
    with open(path or VOCAB_PATH, 'w', encoding='utf-8') as file:
        file.write(json.dumps(vocab, indent=4) + '\n')


# The token name to id map
TOKEN_IDS = {token: index for index, token in enumerate(vocabulary())}


#
# The port of lib/lexicon.js
#

_G2P = None


# The G2P network (lib/models/g2pModel.js) - loaded on first use
def get_g2p():
    global _G2P  # pylint: disable=global-statement
    if _G2P is None:
        _G2P = g2pmodel.G2p(g2pmodel.read_module())
    return _G2P


# Function words - unaccented, with reduced stress
FUNCTION_WORDS = set([
    'a', 'an', 'the', 'of', 'to', 'in', 'on', 'at', 'for', 'and', 'but', 'or', 'nor', 'is', 'are', 'was', 'were', 'be',
    'been', 'am', 'it', 'its', 'that', 'this', 'with', 'as', 'by', 'from', 'i', 'you', 'he', 'she', 'we', 'they', 'me',
    'him', 'her', 'us', 'them', 'my', 'your', 'his', 'our', 'their', 'do', 'does', 'did', 'have', 'has', 'had', 'will',
    'would', 'can', 'could', 'shall', 'should', 'may', 'might', 'must', 'so', 'if', 'than', 'then', 'into', 'onto',
    'up', 'out', 'over', 'about', 'there', 'some', 'just'
])

# Question words - a question starting with one ends with a fall
WH_WORDS = set(['who', 'what', 'where', 'when', 'why', 'how', 'which', 'whose', 'whom'])

# The letters whose names aren't the words the pronouncer says for them alone - an initial's, and a spelled word's
# letters (lib/lexicon.js's letterWords)
LETTER_WORDS = {'a': 'ay', 'i': 'eye'}

# A capital "A" within a sentence is the letter's name, not the article - after a word in its line, nothing but spaces
# between: a note ("held A minor"), "vitamin A" - but after a word in capitals it is a shout's article, and before another
# capitalized word a title's, unless that word is a note's (lib/lexicon.js's letterBefore, letterBeforeChars, and noteWords)
LETTER_BEFORE_REGEX = re.compile(r'[A-Za-z0-9][ \t]+$')
SHOUTED_REGEX = re.compile(r'^[A-Z]{2}')
LETTER_BEFORE_CHARS = 8
NOTE_WORDS_REGEX = re.compile(r'^(?:minor|major|sharp|flat|natural)\.?$', re.IGNORECASE)

# The dotted abbreviations read as words - any other is its letters' names (lib/lexicon.js's dottedWords)
DOTTED_WORDS = {'ie': ['that', 'is'], 'eg': ['for', 'example']}

# Abbreviations
ABBREVIATIONS = {'mr': 'mister', 'mrs': 'missus', 'dr': 'doctor', 'st': 'saint', 'vs': 'versus', 'etc': 'etcetera'}

# Abbreviations only with their period - the months and days, and the titles and the rest that don't end a sentence;
# "No." before a number is "number" (lib/lexicon.js's periodAbbreviations)
PERIOD_ABBREVIATIONS = {
    'jan': 'january', 'feb': 'february', 'apr': 'april', 'jun': 'june', 'jul': 'july', 'aug': 'august', 'sep': 'september',
    'sept': 'september', 'oct': 'october', 'nov': 'november', 'dec': 'december', 'mon': 'monday', 'tue': 'tuesday',
    'tues': 'tuesday', 'thu': 'thursday', 'thur': 'thursday', 'thurs': 'thursday', 'fri': 'friday',
    'prof': 'professor', 'capt': 'captain', 'col': 'colonel', 'lt': 'lieutenant', 'rev': 'reverend',
    'esq': 'esquire', 'jr': 'junior', 'sr': 'senior', 'mt': 'mount', 'vol': 'volume', 'fig': 'figure'
}

# The titles abbreviated before a name - capitalized, with their period, before a capitalized word (lib/lexicon.js's
# titleAbbreviations)
TITLE_ABBREVIATIONS = {
    'Sen': 'senator', 'Gov': 'governor', 'Rep': 'representative', 'Sgt': 'sergeant', 'Cmdr': 'commander', 'Supt': 'superintendent'
}

# The units after a number, by their symbols as written - the unit's words, and its plural's; "sq" and "cu" before one
# are "square" and "cubic" (lib/lexicon.js's units and unitPrefixes)
UNITS = {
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
}
UNIT_PREFIXES = {'sq': 'square', 'cu': 'cubic'}

# "in" after a number is inches where it can't be the preposition - with its period, last in its phrase, or before a
# dimension (lib/lexicon.js's inchWords and inchesNext)
INCH_WORDS = ['inch', 'inches']
INCHES_NEXT_REGEX = re.compile(r'^(?:[.;:!?)×]|x|wide|long|tall|thick|deep)?$')

# "C" or "c" after a number is cups, a recipe's measure, where it can't be another's symbol - after a simple fraction, or
# after a whole number to 12 before a word that isn't a function word; and the kitchen's measures - a fraction of one is
# read plainly, not "of a" (lib/lexicon.js's cupWords, cupsNumber, and kitchenUnits)
CUP_WORDS = ['cup', 'cups']
CUPS_NUMBER_REGEX = re.compile(r'^(?:[1-9]|1[0-2])$')
KITCHEN_UNITS = {'cup', 'tablespoon', 'teaspoon'}

# A simple fraction's denominators - their words, the singular's (lib/lexicon.js's fractionDenominators)
FRACTION_DENOMINATORS = {
    '2': 'half', '3': 'third', '4': 'quarter', '8': 'eighth', '16': 'sixteenth', '32': 'thirty second', '64': 'sixty fourth'
}

# The units written with a slash or a power, anywhere (km/h, m2) - the lengths, the times, and the powers
UNIT_LENGTHS = {'km': 'kilometer', 'm': 'meter', 'cm': 'centimeter', 'mm': 'millimeter', 'mi': 'mile', 'ft': 'foot'}
UNIT_TIMES = {'h': 'hour', 'hr': 'hour', 's': 'second', 'min': 'minute'}
UNIT_POWERS = {'2': 'square', '²': 'square', '3': 'cubic', '³': 'cubic'}

# The symbols read as words - a minus sign before a number too (lib/lexicon.js's symbolWords)
SYMBOL_WORDS = {
    '&': ['and'], '+': ['plus'], '=': ['equals'], '×': ['times'], '±': ['plus', 'or', 'minus'], '≈': ['approximately'],
    '<': ['less', 'than'], '>': ['greater', 'than'], '~': ['about'], '−': ['minus'], '-': ['minus'], '#': ['number']
}

# A web name's marks read as words - a file's or a site's name, an e-mail address, a web address (lib/lexicon.js's
# webMarks)
WEB_MARKS = {'.': 'dot', '/': 'slash', '@': 'at', '_': 'underscore', ':': 'colon'}

# Number words
ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve',
        'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen']
TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']

# The text's tokens - a web name (a web address - to a space, any JavaScript's \s matches - an e-mail address, or a file's
# or a site's name - "example.com", "src/main.js" - with a possessive's -s), a.m. or p.m., a dotted abbreviation (letters
# with their periods, and "Ph.D." or "PhD"), a unit with a slash or a power (km/h, m2), degrees (°, °C, °F), a word, a
# time (10:30, 10:30 a.m., 10pm), a ratio (3:1 - its second number one digit), an amount of money (with its scale - $5
# million, $5M), a simple fraction, a telephone number (555-0142, (775) 555-0142, 1-800-555-0199), two numbers with a
# hyphen (a range or a score - 5-10, 1939-45; with a percent sign), a number of times or a size (3x, 2x4), a dotted
# number (a version or an address - 1.2.3, 192.168.1.1), a number (its thousands grouped by commas or not; with a decimal
# fraction, a percent sign, or an ordinal or plural suffix; a decimal fraction alone - ".75", not after a letter, a
# digit, or a period), a symbol read as a word (a minus sign before a number too, and # - "#1"), or a punctuation mark
# (a parenthesis too - lib/lexicon.js's webTokens, plainTokens, and tokenPattern), matched without case
DIGITS_PATTERN = r'(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)'
MERIDIEM_PATTERN = r'[ap]\.?m\.?(?![a-z])'
WEB_TOKENS = [
    r'https?://[a-z0-9][^\s\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff<>"]*[a-z0-9/]',
    r"[a-z0-9][a-z0-9._+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:'s)?(?![a-z0-9'])",
    r"[a-z][a-z0-9_-]+(?:[./][a-z0-9_-]+)*\.[a-z]{2,}(?:/[a-z0-9_-]+(?:\.[a-z0-9_-]+)*)*(?:'s)?(?![a-z0-9@'])"
]
PLAIN_TOKENS = [
    r'[ap]\.m\.?(?![a-z])',
    r'(?:(?:[a-z]\.)+[a-z]|ph\.?d)\.?(?![a-z])',
    r'(?:km|mi|cm|mm|ft|m)(?:/(?:hr|h|s|min)|[23²³])(?![a-z0-9])',
    r'°(?:[ \t]?[cf](?![a-z]))?',
    r"[a-z][a-z']*\.?",
    rf'\d{{1,2}}(?::\d{{2}}(?!\d)(?:[ \t]*{MERIDIEM_PATTERN})?|[ \t]*{MERIDIEM_PATTERN})',
    r'(?<![\d:.])\d{1,3}:\d(?![\d:])',
    rf'[$£€](?:{DIGITS_PATTERN}(?:\.\d+)?|\.\d+)(?:(?:[ \t\r\n]+(?:thousand|million|billion|trillion)|bn|[kmbt])(?![a-z]))?',
    r'(?<![\d/.])\d{1,2}/(?:2|3|4|8|16|32|64)(?![\d/])',
    r'(?<![\d-])(?:(?:\+?1[- ])?(?:\(\d{3}\)[ \t]?|\d{3}-))?\d{3}-\d{4}(?![\d%-])',
    r'(?<![\d.,/-])\d+-\d+(?![\d/-]|[.,]\d)%?(?![a-z])',
    r'(?<![\d.,])\d+x\d*(?![a-z0-9])',
    r'\d+(?:\.\d+){2,}',
    rf"{DIGITS_PATTERN}(?:\.\d+%?|%|(?:(?:st|nd|rd|th)(?:'s)?|'?s)(?![a-z]))?",
    r'(?<![a-z\d.])\.\d+%?',
    r'[&+=×±≈]|[<>~](?=[ \t]?\d)|#(?=\d)|−(?=\d)|(?<![^ \t\r\n(])-(?=\d)',
    '[.,;:!?()]'
]
TOKEN_REGEX = re.compile('|'.join(WEB_TOKENS + PLAIN_TOKENS), re.ASCII | re.IGNORECASE)
PLAIN_TOKEN_REGEX = re.compile('|'.join(PLAIN_TOKENS), re.ASCII | re.IGNORECASE)
WEB_TOKEN_REGEX = re.compile('(?:' + '|'.join(WEB_TOKENS) + ')$', re.ASCII | re.IGNORECASE)
WEB_PARTS_REGEX = re.compile(r'([./@_:])')
WEB_RUNS_REGEX = re.compile(r'[a-z]+|\d+', re.ASCII)
WEB_SCHEME_REGEX = re.compile(r'^https?://')
WEB_QUERY_REGEX = re.compile(r'[?#].*$')
WEB_ADDRESS_REGEX = re.compile(r'[:@]')
WEB_CAPITAL_REGEX = re.compile(r'\.[A-Z]')
PHONE_TOKEN_REGEX = re.compile(r'^(?:(?:\+?1[- ])?(?:\(\d{3}\)[ \t]?|\d{3}-))?\d{3}-\d{4}$', re.ASCII)
RATIO_REGEX = re.compile(r'^\d+:\d$', re.ASCII)
PAIR_REGEX = re.compile(r'^(\d+)-(\d+)(%?)$', re.ASCII)
TIMES_REGEX = re.compile(r'^\d+x', re.ASCII)
RANGE_YEAR_REGEX = re.compile(r'^[12]\d{3}$', re.ASCII)

# The words before two numbers with a hyphen that make them a range, and the words after a rising pair - a plural or a
# measure (lib/lexicon.js's rangeBefore and rangeAfter)
RANGE_BEFORE = {'pages', 'pp', 'ages', 'aged', 'chapters', 'verses', 'vv', 'lines', 'years', 'from'}
RANGE_AFTER_REGEX = re.compile(r'^(?:[a-z]{2,}[^s]s|people|men|women|children|feet|percent)$')

COMPOUND_UNIT_REGEX = re.compile(r'^([a-z]+)(?:/([a-z]+)|(.))$')
COMPOUND_TOKEN_REGEX = re.compile(r'^[a-z]+[/23²³]')
PLAIN_NUMBER_REGEX = re.compile(r'^(?:\d[\d,]*(?:\.\d+)?|\.\d+|\d+-\d+)$', re.ASCII)
FRACTION_REGEX = re.compile(r'^\d+/\d+$', re.ASCII)
INITIAL_START_REGEX = re.compile(r'^[A-Z]\.')
DOTTED_REGEX = re.compile(r'^(?:(?:[a-z]\.)+[a-z]|ph\.?d)\.?$')
INITIAL_REGEX = re.compile(r'^[A-Z]\.$')
CAPITALS_REGEX = re.compile(r"^([A-Z]{2,})(?:'?s)?\.?$")
CAPITAL_LETTER_REGEX = re.compile(r'^[A-Z]\.?$')
TITLED_REGEX = re.compile(r'^[A-Z][a-z]')
NUMBER_REGEX = re.compile(r'^([\d,]*)(?:\.(\d+))?(\D*)$', re.ASCII)
MONEY_REGEX = re.compile(r'^(\D)([\d,]*)(?:\.(\d+))?(?:\s+([a-z]+)|([a-z]+))?$', re.ASCII)
CALIBER_REGEX = re.compile(r'^\.[1-9]\d{1,2}$', re.ASCII)
DOTTED_NUMBER_REGEX = re.compile(r'^\d+(?:\.\d+){2,}$', re.ASCII)
CALIBER_WORD_REGEX = re.compile(r'^calib(?:er|re)\.?$')
CAMEL_REGEX = re.compile(r'(?<=[a-z])(?<!^Mc)(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})')
PHD_REGEX = re.compile(r'^ph\.?d', re.IGNORECASE)
YEAR_REGEX = re.compile(r'^[1-9]\d{3}$', re.ASCII)
TIME_REGEX = re.compile(r'^\d+(?::|[ \t]*[ap])', re.ASCII)
TIME_WORDS_REGEX = re.compile(r'^(\d+)(?::(\d+))?[ \t]*(?:([ap])\.?m\.?)?$', re.ASCII)
MERIDIEM_REGEX = re.compile(r'^[ap]\.m')
ACCENTED_REGEX = re.compile('[\u00c0-\u024f]')
MARKS_REGEX = re.compile('[\u0300-\u036f]')
PLAIN_LETTERS = {'æ': 'e', 'Æ': 'E', 'œ': 'e', 'Œ': 'E', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D', 'ß': 's'}
PHONE_REGEX = re.compile(r'^([A-Z]+)(\d)?$')


# Spell an integer in words (numberWords)
def number_words(value):
    if value < 20:
        return [ONES[value]]
    if value < 100:
        return [TENS[value // 10]] if value % 10 == 0 else [TENS[value // 10], ONES[value % 10]]
    size, name = next((size, name) for size, name in ((10 ** 12, 'trillion'), (10 ** 9, 'billion'), (10 ** 6, 'million'),
                                                       (10 ** 3, 'thousand'), (100, 'hundred')) if value >= size)
    rest = value % size
    return number_words(value // size) + [name] + ([] if rest == 0 else number_words(rest))


# Spell a year in words - by its hundreds (1972 as nineteen seventy-two, 1900 as nineteen hundred, 1905 as nineteen oh
# five), but a millennium's first years as a number (2000, 2001 as two thousand one) (yearWords)
def year_words(value):
    hundreds, rest = divmod(value, 100)
    if hundreds % 10 == 0 and rest < 10:
        return number_words(value)
    return number_words(hundreds) + (['hundred'] if rest == 0 else (['oh', ONES[rest]] if rest < 10 else number_words(rest)))


# A number word as an ordinal (twenty as twentieth) or a plural (twenty as twenties) (ordinalWord, pluralWord)
ORDINAL_WORDS = {
    'one': 'first', 'two': 'second', 'three': 'third', 'five': 'fifth', 'eight': 'eighth', 'nine': 'ninth', 'twelve': 'twelfth'
}


def ordinal_word(word):
    return ORDINAL_WORDS.get(word) or (f'{word[:-1]}ieth' if word.endswith('y') else f'{word}th')


def plural_word(word):
    return f'{word[:-1]}ies' if word.endswith('y') else ('sixes' if word == 'six' else f'{word}s')


# Digits in words, digit by digit (digitWords)
def digit_words(digits):
    return [ONES[int(digit)] for digit in digits]


# An integer's digits (commas grouping its thousands or not) in words - digit by digit past 15 digits (a number that
# long isn't read as one, and is past a JavaScript double's exact integers) (integerWords)
def integer_words(digits):
    plain = digits.replace(',', '').lstrip('0') or '0'
    return digit_words(plain) if len(plain) > 15 else number_words(int(plain))


# A decimal's fraction in words - digit by digit after the point (fractionWords)
def fraction_words(fraction):
    return ['point'] + digit_words(fraction)


# A caliber's words - its decimal fraction of an inch as it is said: .45 as forty-five, .357 as three fifty-seven, .308
# as three oh eight, and .300 as three hundred (caliberWords)
def caliber_words(fraction):
    rest = fraction[1:]
    if len(fraction) == 2 or rest == '00':
        return number_words(int(fraction))
    return [ONES[int(fraction[0])]] + (['oh', ONES[int(rest)]] if rest[0] == '0' else number_words(int(rest)))


# A simple fraction's words - 1/2 as one half, 3/4 as three quarters; a fraction not under 1 its numbers
# (simpleFractionWords)
def simple_fraction_words(token):
    numerator, denominator = (int(part) for part in token.split('/'))
    if numerator >= denominator:
        return number_words(numerator) + number_words(denominator)
    words = number_words(numerator) + FRACTION_DENOMINATORS[str(denominator)].split(' ')
    if numerator != 1:
        words[-1] += 's'
    return words


# A number token's words - its digits (commas grouping its thousands) in words (integer_words), a four-digit number as
# a year, a decimal's fraction digit by digit (".75" - no digits before the point - as point seven five), a percentage,
# and an ordinal (1st, 22nd, the 8th's) or a plural (1970s, 70's) as its last word's (numberTokenWords)
def number_token_words(token):
    digits, fraction, suffix = NUMBER_REGEX.match(token).groups()
    plural = suffix in ('s', "'s")
    is_year = YEAR_REGEX.match(digits) and fraction is None and (suffix == '' or plural)
    words = year_words(int(digits)) if is_year else (integer_words(digits) if digits else [])
    if fraction is not None:
        words.extend(fraction_words(fraction))
    if suffix == '%':
        words.append('percent')
    elif plural:
        words.append(plural_word(words.pop()))
    elif suffix != '':
        words.append(ordinal_word(words.pop()) + suffix[2:])
    return words


# A part of a dotted number or a web name in words - one or two digits its number, a longer one (or one with a leading
# zero) its digits (partWords)
def part_words(part):
    return digit_words(part) if len(part) > 2 or part.startswith('0') else number_words(int(part))


# A dotted number's words - a version's parts with "point" between them (1.2.3 as one point two point three, 2.0.12 as
# two point zero point twelve), an address's with "dot" (four parts, none over 255 - 192.168.1.1 as one nine two dot one
# six eight dot one dot one); a part of one or two digits is its number, a longer one (or one with a leading zero) its
# digits (dottedNumberWords)
def dotted_number_words(token):
    parts = token.split('.')
    separator = 'dot' if len(parts) == 4 and all(len(part) <= 3 and int(part) <= 255 for part in parts) else 'point'
    words = []
    for index, part in enumerate(parts):
        if index:
            words.append(separator)
        words.extend(part_words(part))
    return words


# A web name's words - a file's or a site's name, an e-mail address, or a web address as it is said: its marks as words,
# a part without a vowel its letters' names, its digits a number or digits, a hyphen a word's break; a web address
# without its scheme, its query, or its last slash; a possessive's -s is its last word's (webWords)
def web_words(token):
    lower = token.lower()
    possessive = '\'s' if lower.endswith('\'s') else ''
    name = WEB_QUERY_REGEX.sub('', WEB_SCHEME_REGEX.sub('', lower.removesuffix('\'s'))).removesuffix('/')
    words = []
    for part in WEB_PARTS_REGEX.split(name):
        if part in WEB_MARKS:
            words.append(WEB_MARKS[part])
        else:
            for run in WEB_RUNS_REGEX.findall(part):
                words.extend(part_words(run) if run[0].isdigit() else [run] if re.search('[aeiouy]', run) else list(run))
    words[-1] += possessive
    return words


# A telephone number's digit groups in words - digit by digit, a zero as "oh" (phoneWords)
def phone_words(token):
    return [['oh' if digit == '0' else ONES[int(digit)] for digit in group] for group in re.findall(r'\d+', token)]


# The currencies' words - the unit, its plural, the hundredth, its plural (currencies)
CURRENCIES = {
    '$': ('dollar', 'dollars', 'cent', 'cents'), '£': ('pound', 'pounds', 'penny', 'pence'), '€': ('euro', 'euros', 'cent', 'cents')
}

# The scales written as a letter after an amount of money ($5M, $135.0B, $10k, $3bn - scaleLetters)
SCALE_LETTERS = {'k': 'thousand', 'm': 'million', 'b': 'billion', 'bn': 'billion', 't': 'trillion'}


# An amount of money's words - $1,234.56 as one thousand two hundred thirty-four dollars and fifty-six cents, $0.50 as
# fifty cents ("$.50" too), $1.5 as one point five dollars, and $5 million (or $5M) as five million dollars (moneyWords)
def money_words(token):
    symbol, dollars, fraction, scale_word, scale_letter = MONEY_REGEX.match(token).groups()
    digits = dollars or '0'
    scale = scale_word or SCALE_LETTERS.get(scale_letter)
    unit, units, hundredth, hundredths = CURRENCIES[symbol]
    value = int(digits.replace(',', ''))
    if fraction is not None and len(fraction) == 2 and scale is None:
        cents = int(fraction)
        words = [] if value == 0 and cents != 0 else integer_words(digits) + [unit if value == 1 else units]
        if cents != 0:
            words.extend(([] if not words else ['and']) + number_words(cents) + [hundredth if cents == 1 else hundredths])
        return words
    words = integer_words(digits) if dollars else []
    if fraction is not None:
        words.extend(fraction_words(fraction))
    if scale is not None:
        words.append(scale)
    words.append(unit if value == 1 and fraction is None and scale is None else units)
    return words


# The letters of a.m. and p.m. as words (meridiemWords)
MERIDIEM_WORDS = {'a': ['ay', 'em'], 'p': ['pee', 'em']}


# A time's words - 10:30 as ten thirty, 10:05 as ten oh five, 10:00 as ten o'clock (14:00 as fourteen hundred), and
# with a.m. or p.m. (10:00 p.m. and 10pm as ten pee em) (timeWords)
def time_words(token):
    hours, minutes, meridiem = TIME_WORDS_REGEX.match(token).groups()
    words = number_words(int(hours))
    if minutes is not None and int(minutes) != 0:
        words.extend(['oh', ONES[int(minutes)]] if int(minutes) < 10 else number_words(int(minutes)))
    elif meridiem is None:
        words.append("o'clock" if 1 <= int(hours) <= 12 else 'hundred')
    return words if meridiem is None else words + MERIDIEM_WORDS[meridiem]


# The context marks of the phrase ends - a phrase end's item in the context sequence (the context network's input)
PHRASE_MARKS = {'comma': ',', 'period': '.', 'question': '?', 'exclamation': '!'}
TITLED_MARK = '*'


# A text's accented Latin letters without their accents - á as a, Ñ as N, and the ligatures as English says them
# (Cæsar, Œdipus) - each letter one letter, so the text keeps its length (plainLetters)
def plain_letters(text):
    def plain(match):
        char = match.group(0)
        return PLAIN_LETTERS.get(char) or MARKS_REGEX.sub('', unicodedata.normalize('NFD', char))

    return ACCENTED_REGEX.sub(plain, text)


# Whether the token "I." at index is the pronoun, not an initial - after a lowercase word and not before an initial
# ("said I.", not "met I. M. Pei" - lib/lexicon.js's isPronoun); tokens are (token as written, offset)
def is_pronoun(tokens, index):
    return index > 0 and 'a' <= tokens[index - 1][0][0] <= 'z' and \
        not (index + 1 < len(tokens) and INITIAL_START_REGEX.match(tokens[index + 1][0]))


# A token's words, each with its offset in the token - a camel-cased word's parts ("JavaScript" as "Java" and "Script",
# "XMLHttp" as "XML" and "Http"), but not a unit's ("kHz"), "PhD", or a name with "Mc" ("McDonald"), and an acronym's -s
# ("CEOs") isn't a part (lib/lexicon.js's camelWords)
def camel_words(token):
    if token.rstrip('.') in UNITS or PHD_REGEX.match(token):
        return [(token, 0)]
    starts = [0] + [match.start() for match in CAMEL_REGEX.finditer(token)] + [len(token)]
    return [(token[start:end], start) for start, end in zip(starts, starts[1:])]


# A matched token's tokens, each with its offset in it - a web name whole (but a match that isn't a name - a sentence's
# period without its space, or an abbreviation's - as its plain tokens), else a camel-cased word's parts (matchTokens)
def match_tokens(token):
    if not WEB_TOKEN_REGEX.match(token):
        return camel_words(token)
    first = token.split('.')[0]
    if WEB_ADDRESS_REGEX.search(token) or not (WEB_CAPITAL_REGEX.search(token) or first.lower() in ABBREVIATIONS or
                                               first.lower() in PERIOD_ABBREVIATIONS or first in TITLE_ABBREVIATIONS):
        return [(token, 0)]
    return [(word, match.start() + start) for match in PLAIN_TOKEN_REGEX.finditer(token) for word, start in camel_words(match.group(0))]


# The words of a unit with a slash or a power, as written - "km/h" as kilometers per hour, "m2" as square meters (the
# plural, but after the number 1); None if it isn't written as a unit is (lib/lexicon.js's compoundUnitWords)
def compound_unit_words(cased, singular):
    match = COMPOUND_UNIT_REGEX.match(cased)
    if not match:
        return None
    length, time, power = match.groups()
    length_word = UNIT_LENGTHS[length] if singular else ('feet' if length == 'ft' else UNIT_LENGTHS[length] + 's')
    return [UNIT_POWERS[power], length_word] if time is None else [length_word, 'per', UNIT_TIMES[time]]


# The front end's items of a text, in order (textToPhrases' first pass) - [(item, offset)]: a word (its text after
# numbers and abbreviations are spelled out) or a phrase end ({'end': name}, only after a word - a parenthesis's comma
# gives way to a punctuation mark right after it), and the offset of its source token in the text. The context sequence
# is the items with the phrase ends as PHRASE_MARKS. An initial - a capital letter with its period (not the pronoun -
# is_pronoun) - is its letter's name, and doesn't end a phrase; nor does a dotted abbreviation.
def text_items(text):
    return capital_items(text)[0]


# A text's items (text_items), its items that are words in capitals, and its capitalized words - (items, capitals:
# {index: the word's capitals - the word without its -s; '' for a capital letter alone}, titled: {index} - "Polish")
def capital_items(text):
    items = []
    capitals = {}
    titled = set()
    parenthesis_end = False

    def end_phrase(end, offset, parenthesis=False):
        nonlocal parenthesis_end
        if items and isinstance(items[-1][0], str):
            items.append(({'end': end}, offset))
            parenthesis_end = parenthesis
        elif parenthesis_end and not parenthesis:
            items[-1] = ({'end': end}, offset)
            parenthesis_end = False

    source = plain_letters(text).replace('‘', '\'').replace('’', '\'')
    tokens = [(word, match.start() + start) for match in TOKEN_REGEX.finditer(source) for word, start in match_tokens(match.group(0))]

    # A token as written, without a last period ('' beyond the text); whether the token at index is a number - a
    # unit's ("5 km", "1 1/2 in"; with "sq" or "cu" between, "5 sq mi") - and whether it is 1; and whether a unit's
    # number is a fraction under 1 alone ("1/4 in." as one quarter of an inch)
    def bare_token(index):
        return tokens[index][0].rstrip('.') if 0 <= index < len(tokens) else ''

    def token_at(index):
        return tokens[index][0] if 0 <= index < len(tokens) else ''

    def is_fraction(index):
        return bool(FRACTION_REGEX.match(token_at(index)))

    def is_range_word(index):
        return bare_token(index).lower() in RANGE_BEFORE

    # (two numbers with a hyphen are a range between years, after a range's word, or in a rising pair with a percent
    # sign or before a plural or a unit)
    def is_range(index):
        low, high, percent = PAIR_REGEX.match(token_at(index)).groups()
        following = bare_token(index + 1)
        is_years = bool(RANGE_YEAR_REGEX.match(low)) and (len(high) == 2 or bool(RANGE_YEAR_REGEX.match(high)))
        return is_years or is_range_word(index - 1) or (int(low) < int(high) and (
            percent != '' or following in UNITS or
            (bool(RANGE_AFTER_REGEX.match(following.lower())) and following.lower() not in FUNCTION_WORDS)))

    def is_number(index):
        return bool(PLAIN_NUMBER_REGEX.match(token_at(index))) or is_fraction(index)

    def number_index(index):
        return index - 2 if token_at(index - 1) in UNIT_PREFIXES else index - 1

    def is_part(index):
        if not is_fraction(index) or is_number(index - 1):
            return False
        numerator, denominator = (int(part) for part in token_at(index).split('/'))
        return numerator < denominator

    for index, (cased, offset) in enumerate(tokens):
        token = cased.lower()
        is_one = token_at(number_index(index)) == '1'
        if WEB_TOKEN_REGEX.match(token):
            items.extend((word, offset) for word in web_words(token))
        elif RATIO_REGEX.match(token):
            # (a ratio - "3:1" as three to one; after a capitalized word, a chapter and its verse - "John 3:5")
            first, second = token.split(':')
            verse = bool(TITLED_REGEX.match(token_at(index - 1)))
            items.extend((word, offset) for word in integer_words(first) + ([] if verse else ['to']) + integer_words(second))
        elif PHONE_TOKEN_REGEX.match(token) and not (len(token) == 8 and is_range(index)):
            for group_index, group in enumerate(phone_words(token)):
                if group_index:
                    end_phrase('comma', offset)
                items.extend((word, offset) for word in group)
        elif PAIR_REGEX.match(token):
            # (two numbers with a hyphen - a range's "to" between them, else a score's numbers)
            low, high = token.split('-')
            words = number_token_words(low) + (['to'] if is_range(index) else []) + number_token_words(high)
            items.extend((word, offset) for word in words)
        elif TIMES_REGEX.match(token):
            # (a number of times - "3x faster" as three times faster - or a size - "2x4" as two by four)
            first, second = token.split('x')
            words = number_token_words(first) + (['times'] if second == '' else ['by'] + number_token_words(second))
            items.extend((word, offset) for word in words)
        elif TIME_REGEX.match(token):
            items.extend((word, offset) for word in time_words(token))
        elif is_fraction(index):
            if is_number(index - 1):
                items.append(('and', offset))
            items.extend((word, offset) for word in simple_fraction_words(token))
        elif CALIBER_REGEX.match(token) and CALIBER_WORD_REGEX.match(token_at(index + 1).lower()):
            # (a caliber - ".45 caliber", ".357-caliber")
            items.extend((word, offset) for word in caliber_words(token[1:]))
        elif DOTTED_NUMBER_REGEX.match(token):
            items.extend((word, offset) for word in dotted_number_words(token))
        elif '0' <= token.removeprefix('.')[:1] <= '9':
            items.extend((word, offset) for word in number_token_words(token))
        elif token[0] in CURRENCIES:
            items.extend((word, offset) for word in money_words(token))
        elif MERIDIEM_REGEX.match(token):
            items.extend((word, offset) for word in MERIDIEM_WORDS[token[0]])
        elif DOTTED_REGEX.match(token):
            letters = token.replace('.', '')
            items.extend((word, offset) for word in DOTTED_WORDS.get(letters) or [LETTER_WORDS.get(letter, letter) for letter in letters])
        elif token[0] == '°':
            items.append(('degree' if is_one else 'degrees', offset))
            if len(token) > 1:
                items.append(('celsius' if token.endswith('c') else 'fahrenheit', offset))
        elif token in SYMBOL_WORDS:
            items.extend((word, offset) for word in SYMBOL_WORDS[token])
        elif COMPOUND_TOKEN_REGEX.match(token):
            words = compound_unit_words(cased, is_one)
            if words is None:
                # (not a unit - "M2": its letters as a word, and its number)
                letters, digit = re.match(r'^([a-z]+)/?(.*)$', token).groups()
                words = [letters] + (number_words(int(digit)) if '0' <= digit <= '9' else [digit] if 'a' <= digit[:1] <= 'z' else [])
            items.extend((word, offset) for word in words)
        elif 'a' <= token[0] <= 'z':
            bare = token[:-1] if token.endswith('.') else token
            cased_bare = bare_token(index)
            inches = cased_bare == 'in' and (token == 'in.' or INCHES_NEXT_REGEX.match(token_at(index + 1).lower()) or
                                             (token_at(index + 1) == ',' and '0' <= token_at(index + 2)[:1] <= '9'))
            following = token_at(index + 1).lower()
            cups = cased_bare in ('C', 'c') and (is_fraction(index - 1) or bool(
                CUPS_NUMBER_REGEX.match(token_at(index - 1)) and 'a' <= following[:1] <= 'z' and
                following.removesuffix('.') not in FUNCTION_WORDS))
            if ((cased_bare in UNITS or inches) and is_number(number_index(index))) or cups:
                # (a fraction's unit - "1/4 in." as one quarter of an inch, "1/2 sq mi" as one half of a square mile; a
                # kitchen measure's, plainly - "1/2 C" as one half cup)
                unit, units = INCH_WORDS if inches else CUP_WORDS if cups else UNITS[cased_bare]
                is_part_of = is_part(number_index(index))
                if is_part_of and number_index(index) == index - 1 and unit not in KITCHEN_UNITS:
                    items.extend([('of', offset), ('an' if unit[0] in 'aeiou' else 'a', offset)])
                items.extend((word, offset) for word in (unit if is_part_of or is_one else units).split(' '))
                if token.endswith('.') and not 'a' <= token_at(index + 1)[:1] <= 'z':
                    end_phrase('period', offset)
            elif cased_bare in UNIT_PREFIXES and is_number(index - 1) and bare_token(index + 1) in UNITS:
                if is_part(index - 1):
                    items.extend([('of', offset), ('a', offset)])
                items.append((UNIT_PREFIXES[cased_bare], offset))
            elif token.endswith('.') and cased_bare in TITLE_ABBREVIATIONS and 'A' <= token_at(index + 1)[:1] <= 'Z':
                items.append((TITLE_ABBREVIATIONS[cased_bare], offset))
            elif bare in ABBREVIATIONS:
                items.append((ABBREVIATIONS[bare], offset))
            elif token.endswith('.') and bare in PERIOD_ABBREVIATIONS:
                items.append((PERIOD_ABBREVIATIONS[bare], offset))
            elif token == 'no.' and index + 1 < len(tokens) and '0' <= tokens[index + 1][0][0] <= '9':
                items.append(('number', offset))
            elif INITIAL_REGEX.match(cased) and not (bare == 'i' and is_pronoun(tokens, index)):
                items.append((LETTER_WORDS.get(bare, bare), offset))
            elif cased == 'A' and LETTER_BEFORE_REGEX.search(source[max(0, offset - LETTER_BEFORE_CHARS):offset]) and \
                    not SHOUTED_REGEX.match(token_at(index - 1)) and \
                    (NOTE_WORDS_REGEX.match(token_at(index + 1)) or not 'A' <= token_at(index + 1)[:1] <= 'Z'):
                # (the letter - "held A minor", "vitamin A" - not a shout's or a title's article)
                capitals[len(items)] = ''
                items.append((LETTER_WORDS['a'], offset))
            else:
                capital = CAPITALS_REGEX.match(cased)
                if capital:
                    capitals[len(items)] = capital.group(1).lower()
                elif CAPITAL_LETTER_REGEX.match(cased):
                    capitals[len(items)] = ''
                elif TITLED_REGEX.match(cased):
                    titled.add(len(items))
                items.append((bare.strip('\''), offset))
                if token.endswith('.'):
                    end_phrase('period', offset)
        elif token == '?':
            end_phrase('question', offset)
        elif token == '!':
            end_phrase('exclamation', offset)
        elif token == '.':
            end_phrase('period', offset)
        elif token in '()':
            end_phrase('comma', offset, True)
        else:
            end_phrase('comma', offset)
    end_phrase('period', len(text))
    return items, capitals, titled


# The context sequence of a text's items - the words, and the phrase ends as their marks; a capitalized word not first
# in its sentence (titled - not first, nor after a sentence's end) is marked ("He spoke Polish" - "polish*"; lib/lexicon.js
# textToPhrases' context)
def context_sequence(items, titled=frozenset()):
    def marked(index):
        return index in titled and index > 0 and (isinstance(items[index - 1][0], str) or items[index - 1][0]['end'] == 'comma')
    return [(item + TITLED_MARK if marked(index) else item) if isinstance(item, str) else PHRASE_MARKS[item['end']]
            for index, (item, _) in enumerate(items)]


# The -s suffix after a pronunciation's last phone - IH0 Z after a sibilant, S after another voiceless consonant, else Z
# (lib/lexicon.js suffixedPhones: a possessive's or a contraction's, a spelled word's; g2p.py's rule-labeled words')
def s_suffix(phones):
    if phones and phones[-1] in ('S', 'Z', 'SH', 'ZH', 'CH', 'JH'):
        return ['IH0', 'Z']
    if phones and phones[-1] in ('P', 'T', 'K', 'F', 'TH'):
        return ['S']
    return ['Z']


# A possessive's word - "gabe's" as "gabe" (a word of two letters or more; "polish's*" as "polish*" - a context item's
# mark stays); None if it isn't one (lib/lexicon.js possessiveWord)
POSSESSIVE_REGEX = re.compile(r"^(.*[a-z]{2})'s(\*?)$")


def possessive_word(item):
    match = POSSESSIVE_REGEX.match(item)
    return match and match.group(1) + match.group(2)


# Tokenize text into phrases (textToPhrases) - [{words: [{text, phones: [{ph, stress}]}], end}];
# pronounce_word(word) gives a word's ARPAbet phones (default: the G2P network's - lib/lexicon.js setPronouncer with
# lib/g2p.js loadG2p, as the app does: a word the network finds ambiguous takes the reading its context network chooses
# from the neighboring words, and a word in capitals the network finds spelled - its spelled head, asked of the word alone
# or beside words in capitals that are read - is its letters' names, with its -s); a possessive is its word's phones (in
# the reading its context chooses) with its -s; readings ({position: phones}, a word's index in the text's words)
# replaces words' phones (the voice training data's aligned readings - readings.py)
def text_to_phrases(text, pronounce_word=None, readings=None):
    items, capitals, titled = capital_items(text)
    spelled = set()
    if pronounce_word is None:
        g2p = get_g2p()
        sequence = context_sequence(items, titled)
        # The words in capitals that are spelled - each asked as a word alone among lowercase words, or as one beside
        # words in capitals that are read (its neighbors in its phrase - one, or both; a capital letter alone is neither)
        read_capitals = {index for index, stem in capitals.items() if stem and not g2p.spelled(stem, True)}
        beside = set()
        for index, stem in capitals.items():
            neighbors = [neighbor for neighbor in (index - 1, index + 1)
                         if 0 <= neighbor < len(items) and isinstance(items[neighbor][0], str) and capitals.get(neighbor) != '']
            if stem and neighbors and all(neighbor in read_capitals for neighbor in neighbors):
                beside.add(index)
        spelled = {index for index, stem in capitals.items() if stem and g2p.spelled(stem, index in beside)}

        # A word's stem's phones - a spelled word's letters' names, the reading the context network chooses for an
        # ambiguous word (its items with a possessive's word in its place), else the default reading
        def pronounce_stem(stem, word, index):
            if index in spelled:
                return [phone for letter in stem for phone in g2p.pronounce(LETTER_WORDS.get(letter, letter))]
            reading = 0
            if g2p.ambiguous(stem):
                items_sequence = sequence if stem == word else \
                    sequence[:index] + [possessive_word(sequence[index])] + sequence[index + 1:]
                reading = g2p.choose_reading(items_sequence, index)
            return g2p.pronounce(stem, reading)
    else:
        def pronounce_stem(stem, _word, _index):
            return pronounce_word(stem)

    # A word's phones - a possessive's (and a spelled word with an -s) its word's with the suffix
    def pronounce_item(word, index):
        stem = capitals[index] if index in spelled else possessive_word(word) or word
        phones = pronounce_stem(stem, word, index)
        return phones if stem == word else phones + s_suffix(phones)
    phrases = []
    words = []
    position = 0
    for index, (item, _) in enumerate(items):
        if not isinstance(item, str):
            end = item['end']
            phrases.append({'words': words, 'end': 'wh' if end == 'question' and words[0]['text'] in WH_WORDS else end})
            words = []
            continue
        phones = []
        word_phones = readings[position] if readings and position in readings else pronounce_item(item, index)
        for phone in word_phones:
            match = PHONE_REGEX.match(phone)
            phones.append({'ph': match.group(1), 'stress': None if match.group(2) is None else int(match.group(2))})
        if item in FUNCTION_WORDS and index not in spelled:
            for phone in phones:
                if phone['stress'] is not None:
                    phone['stress'] = 0
        words.append({'text': item, 'phones': phones})
        position += 1
    return phrases


# Pronounce texts' words ahead - their words (a possessive's, its word), and the stems of their words in capitals, in the
# G2P network's batches (its caches: a word pronounced alone costs many times its share of a batch, and a corpus's
# sentences meet their words one at a time)
def warm(texts):
    words = set()
    for text in texts:
        items, capitals, _ = capital_items(text)
        words.update(possessive_word(item) or item for item, _ in items if isinstance(item, str))
        words.update(stem for stem in capitals.values() if stem)
    get_g2p().pronounce_many(sorted(words))


# The token name of a phone
def phone_token(phone):
    return phone['ph'] if phone['stress'] is None else f'{phone["ph"]}{phone["stress"]}'


# Tokenize text - {'tokens': [name], 'ids': [id], 'words': [{text, start, end}]} (each word's token index range, and
# the phrase-end tokens have no word); pronounce_word and readings as text_to_phrases
def tokenize(text, pronounce_word=None, readings=None):
    tokens = [BOS]
    words = []
    for phrase in text_to_phrases(text, pronounce_word, readings):
        for index, word in enumerate(phrase['words']):
            if index > 0:
                tokens.append(WORD)
            start = len(tokens)
            tokens.extend(phone_token(phone) for phone in word['phones'])
            words.append({'text': word['text'], 'start': start, 'end': len(tokens)})
        tokens.append(PHRASE_ENDS[phrase['end']])
    return {'tokens': tokens, 'ids': [TOKEN_IDS.get(token, TOKEN_IDS[UNK]) for token in tokens], 'words': words}


# The command line - vocab (write vocab.json)
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args != ['vocab']:
        print('usage: python -m picovox_train.frontend vocab', file=sys.stderr)
        return 2
    write_vocab()
    print(f'Wrote {VOCAB_PATH} ({len(vocabulary())} tokens)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
