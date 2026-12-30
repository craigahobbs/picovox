// Licensed under the MIT License
// https://github.com/craigahobbs/picovox/blob/main/LICENSE

// Print the pauses of texts as the package speaks them - for each voice, the silent gaps (ms) inside the audio as shipped
// (the voice's settings - lib/synthesis.js maxCommaPause) and as the model alone predicts them (its speaker, no settings).
// A gap is 100 ms or more below the audio's peak by 35 dB (a stop's closure is part of the gap it touches - some 50 to 80
// ms). For a listener's report of a pause (train/RUNBOOK.md Section 8): how long it is, in which voices, and whether the
// model or the settings decided it.
//
//     node tools/pauses.js [-v voice] "text" ...

import {modelLoader, textBlocks, voiceSpeaker, voiceTable} from '../lib/synthesis.js';
import {concatBlocks} from '../lib/render.js';
import process from 'node:process';


// The audio level's hop (samples - 5 ms at 24 kHz), a gap's depth below the peak (dB), and its shortest length (hops)
const levelHop = 120;
const gapDepth = 35;
const gapHops = 20;


// The silent gaps (ms) inside audio blocks - not the silence it starts with
export function silentGaps(blocks) {
    const samples = concatBlocks(blocks);
    const levels = [];
    for (let start = 0; start + levelHop <= samples.length; start += levelHop) {
        let sum = 0;
        for (let index = start; index < start + levelHop; index++) {
            sum += samples[index] * samples[index];
        }
        levels.push(10 * Math.log10(sum / levelHop + 1e-12));
    }
    const peak = Math.max(...levels);
    const gaps = [];
    let begin = null;
    for (const [index, level] of levels.entries()) {
        const quiet = level < peak - gapDepth;
        if (quiet && begin === null) {
            begin = index;
        } else if (!quiet && begin !== null) {
            if (index - begin >= gapHops && begin > 0) {
                gaps.push(Math.round((index - begin) * levelHop / 24));
            }
            begin = null;
        }
    }
    return gaps;
}


// Main - load the models and print each text's gaps, a line a voice
export async function main(argv, {stdout} = process) {
    const [only, texts] = argv[0] === '-v' ? [argv[1], argv.slice(2)] : [null, argv];
    const model = await modelLoader(() => import('../lib/models/g2pModel.js'), () => import('../lib/models/voiceModel.js'))();
    for (const text of texts) {
        stdout.write(`${text}\n`);
        for (const {key} of voiceTable.filter((voice) => only === null || voice.key === only)) {
            const shipped = silentGaps([...textBlocks(model, text, {'voice': key})]);
            const alone = silentGaps([...textBlocks(model, text, {'speaker': voiceSpeaker(model, key)})]);
            stdout.write(`    ${key.padEnd(8)} shipped ${shipped.join(', ').padEnd(20)} the model alone ${alone.join(', ')}\n`);
        }
    }
}


// The command line
if (import.meta.main) {
    await main(process.argv.slice(2));
}
