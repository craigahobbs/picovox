# Licensed under the MIT License
# https://github.com/craigahobbs/picovox/blob/main/LICENSE

# pylint: disable=missing-class-docstring, missing-function-docstring, missing-module-docstring

import json
import os
import tempfile
import unittest
import unittest.mock

from picovox_train import frontend

from . import parity
from .helpers import captured, run_module


# Texts for the front end - numbers, decimals, abbreviations, quotes, every phrase end, heteronyms
TEXTS = [
    'Call me Ishmael.',
    'Mr. Smith paid $1,234.56 on 3.14 days in 1999; it was 2,000,000 or 1,000,000,000!',
    'Who read the book? He wound the clock, and lead the way.',
    '‘Tis the season’s end: what do you think?',
    ', Leading comma. 21 22 30 100 101 1000',
    'Dr. Who vs. St. Ives etc.',
    'Señor Amadís and Doña Œdipus saw Cæsar in Łódź - Straße, ñ, ŋ.',
    'In 1972, 1905, 1900, and 2001 - the 1970s and 80\'s - the 1st, 22nd, 3rd, and 12th of 23,000,000 (12,3456).',
    'The 8th\'s end, and the 21st\u2019s.',
    'At 10:30 a.m., 9:00 p.m., or 6pm, I am paying 50% - $1,234.56, $0.50, $5 million, £1.50, and €20 - in the a.m.',
    'He left the room (quietly, as always) and closed the door (1818); (Aside.) The end (truly)',
    'Pi is 3.14159265358979323846; 12345678901234567890 and 9,007,199,254,740,993 are long, $12345678901234567.89 too.',
    'Rev. Smith, Esq., Capt. Hook, and Ms. Ames saw No. 5, Vol. 2, and Fig. 3 on Mt. Ida; I said no. No. Gen. Lee, Ch. 4.',
    'Dr. A. B. Jones met I. M. Pei in the U.S. capital. It was Dr. X, said I. So was I.',
    'He has a Ph.D., i.e. a doctorate, e.g. from the U.S.A. or the U.K, a.k.a. Britain. The CEOs met IBM\'s board and NASA\'s.',
    'It is 40,075 km around (24,901 mi), 240,000 km2 or 93,000 sq mi, at 90 km/h and −5 °C (23 °F): 2 + 2 = 4, 3 × 5 & ~10% of 1 kg.',
    'The AI read the TOC, the FBI\'s HTML, and NASA. I did NOT say STOP, US! IT IS A TEST OF THE BBC.',
    'JavaScript\'s XMLHttpRequest on an iPhone, McDonald\'s PhD at 5 kHz: $135.0B, $5M, $10k, $3bn, and $5million.',
    'A glass 3 in wide (7.5 cm), at least 1/4 in. below and 1 1/2 in tall, 1/2 sq mi, 2 Tbsp, 3 in the morning, 1 in 10, 996 KB.',
    'Mix 1/2  C  butter, 1 1/2 c. sugar, 3/4 tsp salt, and 2 C flour; bake at 180 C, not 20 C in the shade, 13 C or 2 C. Add 1/2 C. Stir.',
    'He held A minor, then an A sharp; vitamin A, from A to B, in A Major. A minor problem: A dog read A Tale of Two Cities, '
    '"A man," IT IS A TEST\nA line.',
    'He was pointing a .75 caliber recoilless at my sternum. It weighs .5 grams, up .5% - $.99, or $.5 million, cut .25 in. thick (.3). '
    'A .357-caliber, a .308 calibre, .300 Caliber. A .22 rifle, .05 caliber. The end. .5 is half; 4..5 and a.5',
    'Version 1.2.3 shipped. It runs v2.0.12 and Chrome 120.0.6099.71 at 192.168.1.1, not 10.0.0.1 or 300.1.2.3. Then 01.02.03.',
    'Visit example.com or https://www.example.com/docs/?q=1 today. Email russ@jubilee.gov. Open config.json and index.html in '
    'src/main.js, then my_file2.txt. The end.The start. Mr.Smith left Prof.jones and Sen.Reid on eBay.com, not WWW.EXAMPLE.COM.',
    'Call 555-1234 or (775) 555-0142 before 5, or 1-800-555-0199. In 1939-45 and 1914-1918, pages 12-15, from 9-5, 20-30% off, '
    '5-10 minutes, 10-20 People, 5-6 ft. tall, 5-10 km. He scored 3-2 goals; they lost 14-21 as expected, 14-21 across town.',
    'It was 3x faster on a 2x4, 10x10x10. The ratio is 3:1 or 16:9 at 10:30, John 3:16, #1 of 100:1. Add 2-1/2 cups by 2026-12-16. '
    'Sen. Reid met Gov. Sisolak, Rep. Lee, and Sgt. Pepper. One more rep. Then he stood. One more Rep. then. A Rep.',
    'See www.example.org/ebooks/100 and example.com\'s page, not russ@jubilee.gov\'s. In Mc.Kelvie\'s Annals. Call +1 (862) 555-0188. '
    'Lines 863-1080, Vv. 873-1046, from 775-555-0142. 3:1 odds; see John 3:5 and Genesis 1:1. '
    'Weighing 500-1000 pounds, 500-1000% more, the c.o.n.s.t.r.u.c.t.o.r, call 867-5309 today. '
    'See https://example.com\u00a0Mr. Smith.'
]


class TestFrontend(unittest.TestCase):

    def test_vocabulary(self):
        tokens = frontend.vocabulary()
        self.assertEqual(tokens[:4], ['<pad>', '<unk>', '<bos>', '_'])
        self.assertEqual(len(tokens), 9 + 24 + 45)
        self.assertEqual(frontend.TOKEN_IDS['AH0'], tokens.index('AH0'))

    def test_write_vocab(self):
        # The committed vocab.json is the vocabulary's
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'vocab.json')
            frontend.write_vocab(path)
            with open(path, encoding='utf-8') as file, open(frontend.VOCAB_PATH, encoding='utf-8') as committed:
                self.assertEqual(file.read(), committed.read())

    def test_main(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'vocab.json')
            with unittest.mock.patch.object(frontend, 'VOCAB_PATH', path), captured() as (stdout, _):
                self.assertEqual(frontend.main(['vocab']), 0)
            self.assertEqual(stdout.getvalue(), f'Wrote {path} (78 tokens)\n')
            with open(path, encoding='utf-8') as file:
                self.assertEqual(json.load(file)['tokens'], frontend.vocabulary())
        with captured() as (_, stderr):
            self.assertEqual(frontend.main(['tokens']), 2)
        self.assertEqual(stderr.getvalue(), 'usage: python -m picovox_train.frontend vocab\n')

    def test_main_module(self):
        code, _, stderr = run_module('picovox_train.frontend')
        self.assertEqual(code, 2)
        self.assertIn('usage', stderr)

    def test_get_g2p(self):
        g2p = frontend.get_g2p()
        self.assertIs(frontend.get_g2p(), g2p)
        self.assertIsNotNone(g2p.context)

    def test_number_words(self):
        self.assertEqual(frontend.number_words(0), ['zero'])
        self.assertEqual(frontend.number_words(19), ['nineteen'])
        self.assertEqual(frontend.number_words(40), ['forty'])
        self.assertEqual(frontend.number_words(42), ['forty', 'two'])
        self.assertEqual(frontend.number_words(100), ['one', 'hundred'])
        self.assertEqual(frontend.number_words(1999), ['one', 'thousand', 'nine', 'hundred', 'ninety', 'nine'])
        self.assertEqual(frontend.number_words(2000000), ['two', 'million'])
        self.assertEqual(frontend.number_words(3000000007), ['three', 'billion', 'seven'])
        self.assertEqual(frontend.number_words(4 * 10 ** 12 + 2), ['four', 'trillion', 'two'])

    def test_year_words(self):
        self.assertEqual(frontend.year_words(1972), ['nineteen', 'seventy', 'two'])
        self.assertEqual(frontend.year_words(1900), ['nineteen', 'hundred'])
        self.assertEqual(frontend.year_words(1905), ['nineteen', 'oh', 'five'])
        self.assertEqual(frontend.year_words(1066), ['ten', 'sixty', 'six'])
        self.assertEqual(frontend.year_words(2024), ['twenty', 'twenty', 'four'])

        # A millennium's first years are numbers
        self.assertEqual(frontend.year_words(2000), ['two', 'thousand'])
        self.assertEqual(frontend.year_words(2001), ['two', 'thousand', 'one'])
        self.assertEqual(frontend.year_words(1009), ['one', 'thousand', 'nine'])

    def test_number_token_words(self):
        # Four-digit numbers are years; with commas, or with leading zeros, numbers
        self.assertEqual(frontend.number_token_words('1972'), ['nineteen', 'seventy', 'two'])
        self.assertEqual(frontend.number_token_words('1,972'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two'])
        self.assertEqual(frontend.number_token_words('0972'), ['nine', 'hundred', 'seventy', 'two'])
        self.assertEqual(frontend.number_token_words('19720'), ['nineteen', 'thousand', 'seven', 'hundred', 'twenty'])
        self.assertEqual(frontend.number_token_words('23,000,000'), ['twenty', 'three', 'million'])

        # Past 15 digits, digit by digit (leading zeros aside)
        self.assertEqual(frontend.number_token_words('999,999,999,999,999')[:5], ['nine', 'hundred', 'ninety', 'nine', 'trillion'])
        self.assertEqual(frontend.number_token_words('0001234567890123456'),
                         ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'zero', 'one', 'two', 'three',
                          'four', 'five', 'six'])
        self.assertEqual(len(frontend.number_token_words('7' * 400)), 400)
        self.assertEqual(frontend.number_token_words('0'), ['zero'])

        # Decimals
        self.assertEqual(frontend.number_token_words('3.14'), ['three', 'point', 'one', 'four'])
        self.assertEqual(frontend.number_token_words('.75'), ['point', 'seven', 'five'])
        self.assertEqual(frontend.number_token_words('.5%'), ['point', 'five', 'percent'])
        self.assertEqual(frontend.number_token_words('1972.5'),
                         ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'point', 'five'])

        # Ordinals
        self.assertEqual(frontend.number_token_words('1st'), ['first'])
        self.assertEqual(frontend.number_token_words('12th'), ['twelfth'])
        self.assertEqual(frontend.number_token_words('22nd'), ['twenty', 'second'])
        self.assertEqual(frontend.number_token_words("8th's"), ["eighth's"])
        self.assertEqual(frontend.number_token_words('40th'), ['fortieth'])
        self.assertEqual(frontend.number_token_words('1900th'), ['one', 'thousand', 'nine', 'hundredth'])

        # Plurals
        self.assertEqual(frontend.number_token_words('1970s'), ['nineteen', 'seventies'])
        self.assertEqual(frontend.number_token_words('1900s'), ['nineteen', 'hundreds'])
        self.assertEqual(frontend.number_token_words("80's"), ['eighties'])
        self.assertEqual(frontend.number_token_words('6s'), ['sixes'])

        # Percentages
        self.assertEqual(frontend.number_token_words('50%'), ['fifty', 'percent'])
        self.assertEqual(frontend.number_token_words('3.5%'), ['three', 'point', 'five', 'percent'])
        self.assertEqual(frontend.number_token_words('1972%'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'percent'])

    def test_dotted_number_words(self):
        # A version - its parts' numbers with "point" between; a long part, or one with a leading zero, its digits
        self.assertEqual(frontend.dotted_number_words('1.2.3'), ['one', 'point', 'two', 'point', 'three'])
        self.assertEqual(frontend.dotted_number_words('2.0.12'), ['two', 'point', 'zero', 'point', 'twelve'])
        self.assertEqual(frontend.dotted_number_words('120.0.6099.71'),
                         ['one', 'two', 'zero', 'point', 'zero', 'point', 'six', 'zero', 'nine', 'nine', 'point', 'seventy', 'one'])
        self.assertEqual(frontend.dotted_number_words('01.02.03'), ['zero', 'one', 'point', 'zero', 'two', 'point', 'zero', 'three'])

        # An address - four parts, none over 255 - with "dot" between
        self.assertEqual(frontend.dotted_number_words('192.168.1.1'),
                         ['one', 'nine', 'two', 'dot', 'one', 'six', 'eight', 'dot', 'one', 'dot', 'one'])
        self.assertEqual(frontend.dotted_number_words('10.0.0.1'), ['ten', 'dot', 'zero', 'dot', 'zero', 'dot', 'one'])
        self.assertEqual(frontend.dotted_number_words('300.1.2.3'),
                         ['three', 'zero', 'zero', 'point', 'one', 'point', 'two', 'point', 'three'])

    def test_money_words(self):
        # Dollars and cents
        self.assertEqual(frontend.money_words('$1,234.56'),
                         ['one', 'thousand', 'two', 'hundred', 'thirty', 'four', 'dollars', 'and', 'fifty', 'six', 'cents'])
        self.assertEqual(frontend.money_words('$1.01'), ['one', 'dollar', 'and', 'one', 'cent'])
        self.assertEqual(frontend.money_words('$' + '1' * 16), ['one'] * 16 + ['dollars'])
        self.assertEqual(frontend.money_words('$' + '2' * 16 + '.25'), ['two'] * 16 + ['dollars', 'and', 'twenty', 'five', 'cents'])
        self.assertEqual(frontend.money_words('$1.00'), ['one', 'dollar'])
        self.assertEqual(frontend.money_words('$0.50'), ['fifty', 'cents'])
        self.assertEqual(frontend.money_words('$.50'), ['fifty', 'cents'])
        self.assertEqual(frontend.money_words('$.5'), ['point', 'five', 'dollars'])
        self.assertEqual(frontend.money_words('$0.00'), ['zero', 'dollars'])

        # Whole amounts, decimals, and scales
        self.assertEqual(frontend.money_words('$1'), ['one', 'dollar'])
        self.assertEqual(frontend.money_words('$0'), ['zero', 'dollars'])
        self.assertEqual(frontend.money_words('$1972'), ['one', 'thousand', 'nine', 'hundred', 'seventy', 'two', 'dollars'])
        self.assertEqual(frontend.money_words('$1.5'), ['one', 'point', 'five', 'dollars'])
        self.assertEqual(frontend.money_words('$1 million'), ['one', 'million', 'dollars'])
        self.assertEqual(frontend.money_words('$2.75\nbillion'), ['two', 'point', 'seven', 'five', 'billion', 'dollars'])

        # Scales as a letter
        self.assertEqual(frontend.money_words('$135.0b'), ['one', 'hundred', 'thirty', 'five', 'point', 'zero', 'billion', 'dollars'])
        self.assertEqual(frontend.money_words('$1m'), ['one', 'million', 'dollars'])
        self.assertEqual(frontend.money_words('$10k'), ['ten', 'thousand', 'dollars'])
        self.assertEqual(frontend.money_words('$3bn'), ['three', 'billion', 'dollars'])
        self.assertEqual(frontend.money_words('$1.25t'), ['one', 'point', 'two', 'five', 'trillion', 'dollars'])

        # Pounds and euros
        self.assertEqual(frontend.money_words('£1.50'), ['one', 'pound', 'and', 'fifty', 'pence'])
        self.assertEqual(frontend.money_words('£0.01'), ['one', 'penny'])
        self.assertEqual(frontend.money_words('€20'), ['twenty', 'euros'])

    def test_time_words(self):
        self.assertEqual(frontend.time_words('10:30'), ['ten', 'thirty'])
        self.assertEqual(frontend.time_words('10:05'), ['ten', 'oh', 'five'])
        self.assertEqual(frontend.time_words('12:00'), ['twelve', "o'clock"])
        self.assertEqual(frontend.time_words('14:00'), ['fourteen', 'hundred'])
        self.assertEqual(frontend.time_words('0:00'), ['zero', 'hundred'])

        # With a.m. or p.m.
        self.assertEqual(frontend.time_words('9:00 p.m.'), ['nine', 'pee', 'em'])
        self.assertEqual(frontend.time_words('10:30am'), ['ten', 'thirty', 'ay', 'em'])
        self.assertEqual(frontend.time_words('6pm'), ['six', 'pee', 'em'])
        self.assertEqual(frontend.time_words('7 a.m'), ['seven', 'ay', 'em'])

    def test_text_items(self):
        self.assertEqual(frontend.text_items('Hi, Mr. Lee! 2.5 ‘ok’? ; .'), [
            ('hi', 0), ({'end': 'comma'}, 2), ('mister', 4), ('lee', 8), ({'end': 'exclamation'}, 11), ('two', 13),
            ('point', 13), ('five', 13), ('ok', 18), ({'end': 'question'}, 21)
        ])
        self.assertEqual(frontend.text_items('End.'), [('end', 0), ({'end': 'period'}, 0)])
        self.assertEqual(frontend.text_items('A word'), [('a', 0), ('word', 2), ({'end': 'period'}, 6)])
        self.assertEqual(frontend.text_items('Two . words'), [('two', 0), ({'end': 'period'}, 4), ('words', 6),
                                                              ({'end': 'period'}, 11)])
        self.assertEqual(frontend.text_items(''), [])

        # Numbers - commas group thousands, suffixes are ordinals and plurals, not words
        self.assertEqual(frontend.text_items('1,000,000 1st 4things 12,3456'), [
            ('one', 0), ('million', 0), ('first', 10), ('four', 14), ('things', 15), ('twelve', 22), ({'end': 'comma'}, 24),
            ('thirty', 25), ('four', 25), ('fifty', 25), ('six', 25), ({'end': 'period'}, 29)
        ])

        # Money, percentages, times, and a.m. - not the word am
        self.assertEqual(frontend.text_items('$5 million 50% 6pm a.m. am'), [
            ('five', 0), ('million', 0), ('dollars', 0), ('fifty', 11), ('percent', 11), ('six', 15), ('pee', 15), ('em', 15),
            ('ay', 19), ('em', 19), ('am', 24), ({'end': 'period'}, 26)
        ])

    def test_text_items_initials(self):
        # An initial - a capital letter with its period - is its letter's name ("a" as "ay", "i" as "eye"), and doesn't end
        # the phrase; a lowercase letter's period does
        self.assertEqual(frontend.text_items('Dr. A. B. Lee, I. Pei. Plan a. Go'), [
            ('doctor', 0), ('ay', 4), ('b', 7), ('lee', 10), ({'end': 'comma'}, 13), ('eye', 15), ('pei', 18),
            ({'end': 'period'}, 18), ('plan', 23), ('a', 28), ({'end': 'period'}, 28), ('go', 31), ({'end': 'period'}, 33)
        ])

        # "I." after a lowercase word, and not before an initial, is the pronoun
        self.assertEqual([item for item, _ in frontend.text_items('I. Lee met I. M. Pei, said I. Lee, said I.')],
                         ['eye', 'lee', 'met', 'eye', 'm', 'pei', {'end': 'comma'}, 'said', 'i', {'end': 'period'}, 'lee',
                          {'end': 'comma'}, 'said', 'i', {'end': 'period'}])

    def test_text_items_units(self):
        # A unit after a number is its words - the plural, but after 1; "sq" and "cu" before one are square and cubic;
        # units with a slash or a power, and degrees (as lib/lexicon.js)
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('It is 40,075 km around, 5 mi or 1 km wide, 660 ft. It weighs 1.5 kg'),
                         'it is forty thousand seventy five kilometers around <comma> five miles or one kilometer wide <comma> '
                         'six hundred sixty feet <period> it weighs one point five kilograms <period>')
        self.assertEqual(words('93,000 sq mi, 530 cu mi, 27 GW, 55 mph, 5 mL and 5 sq of it'),
                         'ninety three thousand square miles <comma> five hundred thirty cubic miles <comma> twenty seven gigawatts '
                         '<comma> fifty five miles per hour <comma> five milliliters and five sq of it <period>')
        self.assertEqual(words('5 cy of gravel and 1 cy of sand'),
                         'five cubic yards of gravel and one cubic yard of sand <period>')
        self.assertEqual(words('A km away, 4G and 5 Ma ago'), 'a km away <comma> four g and five ma ago <period>')
        self.assertEqual(words('Its diameter: 3 in'), 'its diameter <comma> three inches <period>')
        self.assertEqual(words('At least 1/4 in. below, 1/2 cm (2 in) and 1 1/2 in wide, 3 in x 4 in'),
                         'at least one quarter of an inch below <comma> one half of a centimeter <comma> two inches <comma> '
                         'and one and one half inches wide <comma> three inches x four inches <period>')
        self.assertEqual(words('3 in the morning, 1 in 10, 1 in.'), 'three in the morning <comma> one in ten <comma> one inch <period>')
        self.assertEqual(words('3 in, 4 in, 1 in, one out'), 'three inches <comma> four inches <comma> one in <comma> one out <period>')
        self.assertEqual(words('1 sq mi, 1/2 sq mi, 2 Tbsp, 1 tsp, and 5 ft. tall'),
                         'one square mile <comma> one half of a square mile <comma> two tablespoons <comma> one teaspoon <comma> '
                         'and five feet tall <period>')
        self.assertEqual(words('1/2  C  butter, 1 1/2 c. sugar, 3/4 C. milk, 2 C flour, 1/4 tsp salt, 12 c broth'),
                         'one half cup butter <comma> one and one half cups sugar <comma> three quarters cup milk <comma> '
                         'two cups flour <comma> one quarter teaspoon salt <comma> twelve cups broth <period>')
        self.assertEqual(words('At 180 C until done, 20 C in the shade, 13 C flour, 1.5 C warmer, 2 C, vitamin C, 5 C'),
                         'at one hundred eighty c until done <comma> twenty c in the shade <comma> thirteen c flour <comma> '
                         'one point five c warmer <comma> two c <comma> vitamin c <comma> five c <period>')
        self.assertEqual(words('Add 1/2 C. Then stir'), 'add one half cup <period> then stir <period>')
        self.assertEqual(words('He held A minor, then an A sharp; vitamin A, from A to B, in A Major. Plan  A'),
                         'he held ay minor <comma> then an ay sharp <comma> vitamin ay <comma> from ay to b <comma> in ay major '
                         '<period> plan ay <period>')
        self.assertEqual(words('A minor problem: A dog read A Tale of Two Cities, "A man," THIS IS A TEST\nA line'),
                         'a minor problem <comma> a dog read a tale of two cities <comma> a man <comma> this is a test a line <period>')
        self.assertEqual(frontend.capital_items('the Us A team')[1], {2: ''})
        self.assertEqual(words('the Us A team, TELL US A story'), 'the us ay team <comma> tell us a story <period>')
        self.assertEqual(words(', km and , 5 km'), 'km and <comma> five kilometers <period>')
        self.assertEqual(words('3/8, 7/16, 3/32, 1/64, 4/4, 9/11'),
                         'three eighths <comma> seven sixteenths <comma> three thirty seconds <comma> one sixty fourth <comma> '
                         'four four <comma> nine eleven <period>')
        self.assertEqual(words('996 KB, 1 kB, 1.5 MB, 10 GB, and 2 TB'),
                         'nine hundred ninety six kilobytes <comma> one kilobyte <comma> one point five megabytes <comma> ten gigabytes '
                         '<comma> and two terabytes <period>')
        self.assertEqual(words('km away at 10 ft/s over 5 sq'), 'km away at ten feet per second over five sq <period>')
        self.assertEqual(words('At 90 km/h, 1 m/s, 240,000 km2, 3 m³ and 1 ft2 at 0 °C (32 °F), a 350° view, 1° off'),
                         'at ninety kilometers per hour <comma> one meter per second <comma> two hundred forty thousand square '
                         'kilometers <comma> three cubic meters and one square foot at zero degrees celsius <comma> thirty two degrees '
                         'fahrenheit <comma> a three hundred fifty degrees view <comma> one degree off <period>')
        self.assertEqual(words('On the M2, the M² and KM/H'), 'on the m two <comma> the m and km h <period>')
        self.assertEqual(frontend.text_items('5 km')[1], ('kilometers', 2))

    def test_text_items_decimals(self):
        # A decimal fraction alone - its point isn't a sentence's end; money and a unit's number too; and a caliber is said
        # as a number (as lib/lexicon.js)
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('It weighs .5 grams, up .5% - $.99, or $.5 million, cut .25 in. thick (.3). The end. .5 is half.'),
                         'it weighs point five grams <comma> up point five percent ninety nine cents <comma> or point five million '
                         'dollars <comma> cut point two five inches thick <comma> point three <period> the end <period> point five '
                         'is half <period>')
        self.assertEqual(words('It is 4..5 and a.5'), 'it is four <period> five and a <period> five <period>')
        self.assertEqual(words('It is .45'), 'it is point four five <period>')
        self.assertEqual(words('He was pointing a .75 caliber recoilless at my sternum.'),
                         'he was pointing a seventy five caliber recoilless at my sternum <period>')
        self.assertEqual(words('A .357-caliber, a .308 calibre, .300 Caliber. A .22 rifle, .05 caliber'),
                         'a three fifty seven caliber <comma> a three oh eight calibre <comma> three hundred caliber <period> '
                         'a point two two rifle <comma> point zero five caliber <period>')

    def test_text_items_symbols(self):
        # The symbols read as words - a minus sign before a number (a hyphen only after a space or an opening parenthesis)
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('Tom & Jerry: 2 + 2 = 4, 3 × 5, ±2 ≈ 2, ~500, <10 and >5, a < b'),
                         'tom and jerry <comma> two plus two equals four <comma> three times five <comma> plus or minus two '
                         'approximately two <comma> about five hundred <comma> less than ten and greater than five <comma> a b <period>')
        self.assertEqual(words('−5 °C, -3 (-2) and 1939-45 − x'),
                         'minus five degrees celsius <comma> minus three <comma> minus two <comma> and nineteen thirty nine to forty '
                         'five x <period>')

    def test_text_items_web(self):
        # A site's or a file's name, an e-mail address, and a web address - a name's dot isn't a sentence's end (as
        # lib/lexicon.js)
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('Visit example.com. Open config.json and index.html in src/main.js, then my_file2.txt.'),
                         'visit example dot com <period> open config dot json and index dot h t m l in s r c slash main dot j s '
                         '<comma> then my underscore file two dot t x t <period>')
        self.assertEqual(words('Email russ@jubilee.gov or see https://www.example.com/docs/ today.'),
                         'email russ at jubilee dot gov or see w w w dot example dot com slash docs today <period>')

        # A path after a site's name, and a possessive's -s
        self.assertEqual(words('See www.example.org/ebooks/100 and example.com\'s page, not russ@jubilee.gov\'s.'),
                         'see w w w dot example dot org slash ebooks slash one zero zero and example dot com\'s page <comma> not russ '
                         'at jubilee dot gov\'s <period>')
        self.assertEqual(words('In Mc.Kelvie\'s Annals'), 'in mc <period> kelvie\'s annals <period>')

        # Not a name - a sentence's period without its space, and an abbreviation's: its plain tokens, at their offsets
        self.assertEqual(words('The end.The start. Mr.Smith left Prof.jones and Sen.Reid. See i.e. this at 5 p.m. in the U.S.A. now'),
                         'the end <period> the start <period> mister smith left professor jones and senator reid <period> see that '
                         'is this at five pee em in the u s ay now <period>')
        self.assertEqual(frontend.text_items('The end.The start'), [
            ('the', 0), ('end', 4), ({'end': 'period'}, 4), ('the', 8), ('start', 12), ({'end': 'period'}, 17)
        ])
        self.assertEqual(frontend.text_items('Mr.iPhone at a.com'), [
            ('mister', 0), ('i', 3), ('phone', 4), ('at', 10), ('a', 13), ({'end': 'period'}, 13), ('com', 15), ({'end': 'period'}, 18)
        ])

    def test_web_words(self):
        self.assertEqual(frontend.web_words('example.com'), ['example', 'dot', 'com'])
        self.assertEqual(frontend.web_words('Sub-Domain.Example.org'), ['sub', 'domain', 'dot', 'example', 'dot', 'org'])
        self.assertEqual(frontend.web_words('archive2.tar.gz'), ['archive', 'two', 'dot', 'tar', 'dot', 'g', 'z'])
        self.assertEqual(frontend.web_words('Example.com\'s'), ['example', 'dot', 'com\'s'])
        self.assertEqual(frontend.web_words('photo1024.png'), ['photo', 'one', 'zero', 'two', 'four', 'dot', 'p', 'n', 'g'])
        self.assertEqual(frontend.web_words('first.last@mail.example.com'),
                         ['first', 'dot', 'last', 'at', 'mail', 'dot', 'example', 'dot', 'com'])

        # A web address - its scheme, its query, and its last slash unsaid; a port; an empty part
        self.assertEqual(frontend.web_words('http://example.com'), ['example', 'dot', 'com'])
        self.assertEqual(frontend.web_words('https://example.com/a//b/?q=1#top'),
                         ['example', 'dot', 'com', 'slash', 'a', 'slash', 'slash', 'b'])
        self.assertEqual(frontend.web_words('https://example.com:8080/x'),
                         ['example', 'dot', 'com', 'colon', 'eight', 'zero', 'eight', 'zero', 'slash', 'x'])

    def test_phone_words(self):
        self.assertEqual(frontend.phone_words('555-0142'), [['five', 'five', 'five'], ['oh', 'one', 'four', 'two']])
        self.assertEqual(frontend.phone_words('+1 800-555-0199')[0], ['one'])
        self.assertEqual(frontend.phone_words('(775) 555-0142'),
                         [['seven', 'seven', 'five'], ['five', 'five', 'five'], ['oh', 'one', 'four', 'two']])

    def test_text_items_ranges(self):
        # A telephone number, digit by digit - a pause between its groups
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('Call 555-1234 or (775) 555-0142 before 5, or 1-800-555-0199.'),
                         'call five five five <comma> one two three four or seven seven five <comma> five five five <comma> oh one '
                         'four two before five <comma> or one <comma> eight oh oh <comma> five five five <comma> oh one nine nine '
                         '<period>')

        # A one before the area code; and after a range's word, a range
        self.assertEqual(words('Call +1 (862) 555-0188.'),
                         'call one <comma> eight six two <comma> five five five <comma> oh one eight eight <period>')
        self.assertEqual(words('Lines 863-1080, Vv. 873-1046, from 775-555-0142'),
                         'lines eight hundred sixty three to ten eighty <comma> vv <period> eight hundred seventy three to ten forty '
                         'six <comma> from seven seven five <comma> five five five <comma> oh one four two <period>')

        # A rising pair before a plural or a unit, or with a percent sign, is a range too - not a telephone number
        self.assertEqual(words('Weighing 500-1000 pounds, 100-2000 people, 250-1000 km, 500-1000% more; call 867-5309 today.'),
                         'weighing five hundred to one thousand pounds <comma> one hundred to two thousand people <comma> two '
                         'hundred fifty to one thousand kilometers <comma> five hundred to one thousand percent more <comma> call '
                         'eight six seven <comma> five three oh nine today <period>')

        # A range - years, after a range's word, with a percent sign, or a rising pair before a plural or a unit
        self.assertEqual(words('In 1939-45 and 1914-1918, pages 12-15, from 9-5, 20-30% off, 5-10 minutes, 10-20 People, 5-6 ft. '
                               'tall, 5-10 km.'),
                         'in nineteen thirty nine to forty five and nineteen fourteen to nineteen eighteen <comma> pages twelve to '
                         'fifteen <comma> from nine to five <comma> twenty to thirty percent off <comma> five to ten minutes <comma> '
                         'ten to twenty people <comma> five to six feet tall <comma> five to ten kilometers <period>')

        # A score - a falling pair, a pair before a function word or a word in -ss, a pair alone; not three numbers, a
        # decimal, a mixed number, or a date
        self.assertEqual(words('He scored 3-2 goals; they lost 14-21 as expected, 14-21 across town, 14-21. It was 1-2-3 and 5-10.5 '
                               'then. It ended 3-2'),
                         'he scored three two goals <comma> they lost fourteen twenty one as expected <comma> fourteen twenty one '
                         'across town <comma> fourteen twenty one <period> it was one two three and five ten point five then '
                         '<period> it ended three two <period>')
        self.assertEqual(words('Add 2-1/2 cups by 2026-12-16'), 'add two and one half cups by twenty twenty six twelve sixteen <period>')

        self.assertEqual(words('3:1 odds; see John 3:5 and Genesis 1:1'),
                         'three to one odds <comma> see john three five and genesis one one <period>')

        # A number of times, a size, a ratio (not a time), and a number sign
        self.assertEqual(words('It was 3x faster on a 2x4. The ratio is 3:1 or 16:9 at 10:30, John 3:16, #1 of 100:1, Psalm 119:105.'),
                         'it was three times faster on a two by four <period> the ratio is three to one or sixteen to nine at ten '
                         'thirty <comma> john three sixteen <comma> number one of one hundred to one <comma> psalm one hundred '
                         'nineteen <comma> one hundred five <period>')

    def test_text_items_titles(self):
        # A title before a name - capitalized, with its period, before a capitalized word
        def words(text):
            return ' '.join(item if isinstance(item, str) else f'<{item["end"]}>' for item, _ in frontend.text_items(text))
        self.assertEqual(words('Sen. Reid met Gov. Sisolak, Rep. Lee, Sgt. Pepper, Cmdr. Data, and Supt. Chalmers.'),
                         'senator reid met governor sisolak <comma> representative lee <comma> sergeant pepper <comma> commander data '
                         '<comma> and superintendent chalmers <period>')
        self.assertEqual(words('One more rep. Then he stood. One more Rep. then. A Rep.'),
                         'one more rep <period> then he stood <period> one more rep <period> then <period> a rep <period>')

    def test_text_items_dotted(self):
        # A dotted abbreviation is its letters' names - "i.e." and "e.g." their words - and doesn't end the phrase
        self.assertEqual(frontend.text_items('A Ph.D., i.e. e.g. the U.S.A. or U.K, a.k.a. it. At 5 p.m.'), [
            ('a', 0), ('p', 2), ('h', 2), ('d', 2), ({'end': 'comma'}, 7), ('that', 9), ('is', 9), ('for', 14), ('example', 14),
            ('the', 19), ('u', 23), ('s', 23), ('ay', 23), ('or', 30), ('u', 33), ('k', 33), ({'end': 'comma'}, 36), ('ay', 38),
            ('k', 38), ('ay', 38), ('it', 45), ({'end': 'period'}, 45), ('at', 49), ('five', 52), ('pee', 52), ('em', 52),
            ({'end': 'period'}, 58)
        ])

    def test_text_items_camel(self):
        # A camel-cased word is its parts, each at its offset - but not a unit, PhD, a name with "Mc", or an acronym's -s
        self.assertEqual(frontend.text_items('JavaScript, iPhone XMLHttp'), [
            ('java', 0), ('script', 4), ({'end': 'comma'}, 10), ('i', 12), ('phone', 13), ('xml', 19), ('http', 22),
            ({'end': 'period'}, 26)
        ])
        self.assertEqual([item for item, _ in frontend.text_items('5 kHz, McDonald, CEOs, a PhD, PhDs, $135.0B') if isinstance(item, str)],
                         ['five', 'kilohertz', 'mcdonald', 'ceos', 'a', 'p', 'h', 'd', 'phds',
                          'one', 'hundred', 'thirty', 'five', 'point', 'zero', 'billion', 'dollars'])

    def test_capital_items(self):
        # The words in capitals - two letters or more, with a period or not
        items, capitals, _ = frontend.capital_items('The AI, I say, is NOT Ai or A.I. or OK\'d: US.')
        self.assertEqual([item for item, _ in items if isinstance(item, str)],
                         ['the', 'ai', 'i', 'say', 'is', 'not', 'ai', 'or', 'ay', 'eye', 'or', 'ok\'d', 'us'])
        self.assertEqual(capitals, {1: 'ai', 3: '', 7: 'not', 15: 'us'})

        # ... with their -s
        items, capitals, _ = frontend.capital_items('CEOs, IBM\'s US\'s As and KING\'S.')
        self.assertEqual([item for item, _ in items if isinstance(item, str)], ['ceos', 'ibm\'s', 'us\'s', 'as', 'and', 'king\'s'])
        self.assertEqual(capitals, {0: 'ceo', 2: 'ibm', 3: 'us'})

        # ... and the capitalized words
        _, _, titled = frontend.capital_items('Polish it. He spoke Polish, Ok, and JavaScript; NOT A.')
        self.assertEqual(titled, {0, 3, 5, 7, 10, 11})

    def test_text_items_parentheses(self):
        # An aside's parentheses are comma breaks, unless a punctuation mark right after one ends the phrase
        self.assertEqual(frontend.text_items('Go (now, ok) home (1818); (Aside.) the end (truly)'), [
            ('go', 0), ({'end': 'comma'}, 3), ('now', 4), ({'end': 'comma'}, 7), ('ok', 9), ({'end': 'comma'}, 11),
            ('home', 13), ({'end': 'comma'}, 18), ('eighteen', 19), ('eighteen', 19), ({'end': 'comma'}, 24), ('aside', 27),
            ({'end': 'period'}, 27), ('the', 35), ('end', 39), ({'end': 'comma'}, 43), ('truly', 44), ({'end': 'period'}, 50)
        ])

    def test_text_items_period_abbreviations(self):
        # The months and days only with their period (as lib/lexicon.js)
        self.assertEqual([item for item, _ in frontend.text_items('On Mon. Nov. 5, mon ami, Aug. sat.') if isinstance(item, str)],
                         ['on', 'monday', 'november', 'five', 'mon', 'ami', 'august', 'sat'])
        self.assertEqual(frontend.PERIOD_ABBREVIATIONS['sept'], 'september')
        self.assertEqual([item for item, _ in frontend.text_items('Rev. Ames saw No. 5; I said no. No.') if isinstance(item, str)],
                         ['reverend', 'ames', 'saw', 'number', 'five', 'i', 'said', 'no', 'no'])

    def test_text_items_accents(self):
        # Accented letters lose their accents and the ligatures read as English says them, the offsets unchanged
        self.assertEqual(frontend.text_items('Señor Amadís, Œdipus Cæsar Straße ŋa'), [
            ('senor', 0), ('amadis', 6), ({'end': 'comma'}, 12), ('edipus', 14), ('cesar', 21), ('strase', 27), ('a', 35),
            ({'end': 'period'}, 36)
        ])
        self.assertEqual(frontend.plain_letters('ÀÉÎÕÜÑçøÆœŁđ'), 'AEIOUNcoEeLd')

    def test_context_sequence(self):
        self.assertEqual(frontend.context_sequence(frontend.text_items('Hi, there! Ok? Yes.')),
                         ['hi', ',', 'there', '!', 'ok', '?', 'yes', '.'])

        # A capitalized word not first in its sentence is marked
        items, _, titled = frontend.capital_items('Polish it. He spoke Polish, Ok, and JavaScript; NOT A.')
        self.assertEqual(frontend.context_sequence(items, titled),
                         ['polish', 'it', '.', 'he', 'spoke', 'polish*', ',', 'ok*', ',', 'and', 'java*', 'script*', ',', 'not', 'ay',
                          '.'])

    def test_text_to_phrases(self):
        phones = {'who': ['HH', 'UW1'], 'is': ['IH1', 'Z'], 'it': ['IH1', 'T'], 'go': ['G', 'OW1']}
        phrases = frontend.text_to_phrases('Who is it? Go!', phones.get)
        self.assertEqual([phrase['end'] for phrase in phrases], ['wh', 'exclamation'])
        self.assertEqual(phrases[0]['words'][1], {'text': 'is', 'phones': [{'ph': 'IH', 'stress': 0}, {'ph': 'Z', 'stress': None}]})
        self.assertEqual(phrases[1]['words'][0]['phones'][1], {'ph': 'OW', 'stress': 1})
        self.assertEqual([phrase['end'] for phrase in frontend.text_to_phrases('Is it?', phones.get)], ['question'])

        # The aligned readings replace words' phones
        phrases = frontend.text_to_phrases('Go go.', phones.get, readings={1: ['G', 'UW1']})
        self.assertEqual([word['phones'][1]['ph'] for word in phrases[0]['words']], ['OW', 'UW'])

    def test_text_to_phrases_spelled(self):
        # A word in capitals the G2P's spelled head finds spelled is its letters' names - not a function word, nor an
        # ambiguous one
        letters = {'ay': ['EY1'], 'eye': ['AY1'], 'u': ['Y', 'UW1'], 's': ['EH1', 'S']}
        g2p = unittest.mock.Mock()
        g2p.pronounce.side_effect = lambda word, reading=0: letters.get(word, ['R', 'IY1', 'D'] if reading else ['W', 'ER1', 'D'])
        g2p.ambiguous.side_effect = lambda word: word in ('us', 'read')
        g2p.choose_reading.return_value = 1
        g2p.spelled.side_effect = lambda word, beside=False: word == 'ai' or (word == 'us' and not beside)
        with unittest.mock.patch.object(frontend, 'get_g2p', return_value=g2p):
            phrases = frontend.text_to_phrases('The AI, US. Not us; I read. NOT US, the US AI. US, NOT them; NOT US AI, tell US A '
                                               'lie, NOT US A')
        phones = [[' '.join(frontend.phone_token(phone) for phone in word['phones']) for word in phrase['words']] for phrase in phrases]

        # ("us" is spelled alone among lowercase words or beside a spelled word, read beside words in capitals that are
        # read - its neighbors in its phrase, both if it has two; a capital letter alone is neither)
        self.assertEqual(phones, [['W ER0 D', 'EY1 AY1'], ['Y UW1 EH1 S'], ['W ER1 D', 'R IY0 D'], ['W ER0 D', 'R IY1 D'],
                                  ['W ER1 D', 'R IY0 D'], ['W ER0 D', 'Y UW1 EH1 S', 'EY1 AY1'], ['Y UW1 EH1 S'], ['W ER1 D', 'W ER0 D'],
                                  ['W ER1 D', 'Y UW1 EH1 S', 'EY1 AY1'], ['W ER1 D', 'Y UW1 EH1 S', 'W ER0 D', 'W ER1 D'],
                                  ['W ER1 D', 'R IY0 D', 'W ER0 D']])
        self.assertEqual(sorted({(call.args[0], call.args[1] if len(call.args) > 1 else False) for call in g2p.spelled.call_args_list}),
                         [('ai', False), ('ai', True), ('not', False), ('not', True), ('us', False), ('us', True)])

        # A spelled word's -s follows its last letter's name
        with unittest.mock.patch.object(frontend, 'get_g2p', return_value=g2p):
            phrases = frontend.text_to_phrases('AIs, the US\'s NOTs')
        self.assertEqual([[frontend.phone_token(phone) for phone in word['phones']] for phrase in phrases for word in phrase['words']],
                         [['EY1', 'AY1', 'Z'], ['W', 'ER0', 'D'], ['Y', 'UW1', 'EH1', 'S', 'IH0', 'Z'], ['W', 'ER1', 'D']])

    def test_s_suffix(self):
        self.assertEqual(frontend.s_suffix(['K', 'AE1', 'T']), ['S'])
        self.assertEqual(frontend.s_suffix(['B', 'AH1', 'S']), ['IH0', 'Z'])
        self.assertEqual(frontend.s_suffix(['D', 'AO1', 'G']), ['Z'])
        self.assertEqual(frontend.s_suffix([]), ['Z'])

    def test_possessive_word(self):
        self.assertEqual(frontend.possessive_word('gabe\'s'), 'gabe')
        self.assertEqual(frontend.possessive_word('polish\'s*'), 'polish*')
        self.assertEqual(frontend.possessive_word('o\'brien\'s'), 'o\'brien')
        self.assertIsNone(frontend.possessive_word('p\'s'))
        self.assertIsNone(frontend.possessive_word('gabes'))

    def test_text_to_phrases_possessive(self):
        # A possessive (a contraction's -s too) is its word's phones with its -s - the pronouncer is asked of the word (a
        # word of one letter whole)
        phones = {'fox': ['F', 'AA1', 'K', 'S'], 'pat': ['P', 'AE1', 'T'], 'gabe': ['G', 'EY1', 'B'], 'p\'s': ['P', 'IY1', 'Z']}
        phrases = frontend.text_to_phrases('The fox\'s, Pat\'s, Gabe\'s P\'s', lambda word: phones.get(word, ['W', 'ER1', 'D']))
        spoken = [[' '.join(frontend.phone_token(phone) for phone in word['phones']) for word in phrase['words']] for phrase in phrases]
        self.assertEqual(spoken, [['W ER0 D', 'F AA1 K S IH0 Z'], ['P AE1 T S'], ['G EY1 B Z', 'P IY1 Z']])

        # An ambiguous word's possessive takes the reading its context chooses for the word - the items' word in its
        # place, its capital's mark kept
        g2p = unittest.mock.Mock()
        g2p.pronounce.side_effect = lambda word, reading=0: \
            (['R', 'IY1', 'D'] if reading else ['R', 'EH1', 'D']) if word == 'read' else ['W', 'ER1', 'D']
        g2p.ambiguous.side_effect = lambda word: word == 'read'
        g2p.choose_reading.side_effect = lambda items, index: int(items[index - 1] == 'the')
        g2p.spelled.return_value = False
        with unittest.mock.patch.object(frontend, 'get_g2p', return_value=g2p):
            phrases = frontend.text_to_phrases('The read\'s end. He saw Read\'s end')
        spoken = [[' '.join(frontend.phone_token(phone) for phone in word['phones']) for word in phrase['words']] for phrase in phrases]
        self.assertEqual(spoken, [['W ER0 D', 'R IY1 D Z', 'W ER1 D'], ['W ER0 D', 'W ER1 D', 'R EH1 D Z', 'W ER1 D']])
        self.assertEqual([call.args for call in g2p.choose_reading.call_args_list], [
            (['the', 'read', 'end', '.', 'he', 'saw', 'read\'s*', 'end', '.'], 1),
            (['the', 'read\'s', 'end', '.', 'he', 'saw', 'read*', 'end', '.'], 6)
        ])

    def test_warm(self):
        # The texts' words, and the stems of their words in capitals, are pronounced ahead in one call
        g2p = unittest.mock.Mock()
        with unittest.mock.patch.object(frontend, 'get_g2p', return_value=g2p):
            frontend.warm(['The AIs read, I read.', 'Go 2 A. Gabe\'s P\'s'])
        # (a number is its words, a capital letter alone its name, a possessive its word)
        g2p.pronounce_many.assert_called_once_with(['ai', 'ais', 'ay', 'gabe', 'go', 'i', 'p\'s', 'read', 'the', 'two'])

    def test_tokenize(self):
        result = frontend.tokenize('Go, go.', {'go': ['G', 'OW1']}.get)
        self.assertEqual(result['tokens'], ['<bos>', 'G', 'OW1', '<comma>', 'G', 'OW1', '<period>'])
        self.assertEqual(result['ids'], [frontend.TOKEN_IDS[token] for token in result['tokens']])
        self.assertEqual(result['words'], [{'text': 'go', 'start': 1, 'end': 3}, {'text': 'go', 'start': 4, 'end': 6}])
        result = frontend.tokenize('Big cat.', {'big': ['B', 'IH1', 'G'], 'cat': ['K', 'XX1']}.get)
        self.assertEqual(result['tokens'], ['<bos>', 'B', 'IH1', 'G', '_', 'K', 'XX1', '<period>'])
        self.assertEqual(result['ids'][-2], frontend.TOKEN_IDS['<unk>'])
        self.assertEqual(frontend.phone_token({'ph': 'K', 'stress': None}), 'K')

    def test_tokenize_javascript(self):
        # The front end tokenizes as lib/tokens.js does (the parity check - tools/parity.js - with the package's G2P network
        # and context network)
        parity.inputs(self, 'tokenize', {'texts': TEXTS})
        expected = parity.outputs('tokenize')
        self.assertEqual(len(expected), len(TEXTS))
        for text, js_result in zip(TEXTS, expected):
            self.assertEqual(frontend.tokenize(text), js_result, text)
