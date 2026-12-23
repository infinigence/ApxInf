import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch
import whisper


def normalize(text):
    return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold()
                   if unicodedata.category(char)[0] in 'LN')


def distance(expected, actual):
    row = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        previous, row = row, [i]
        for j, right in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
    return row[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('cases', type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    model = whisper.load_model(str(args.checkpoint), device='cuda')
    for case in args.cases.read_text().splitlines():
        name, text = case.split('\t', 1)
        expected = normalize(text)
        for arm in ('official-greedy', 'native-prepared'):
            pcm = np.load(args.cases.parent / f'{name}-{arm}.npy', allow_pickle=False)
            transcription = model.transcribe(resample_poly(pcm, 2, 3), language='zh', temperature=0.0,
                                             condition_on_previous_text=False, verbose=None)['text']
            errors = distance(expected, normalize(transcription))
            print(json.dumps(dict(case=name, arm=arm, text=text, transcription=transcription,
                                  errors=errors, characters=len(expected), cer=errors / len(expected)),
                             ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
