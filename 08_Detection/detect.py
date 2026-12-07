"""Command line sketch detector."""
import argparse
import json
import sys
from pathlib import Path
from detector import detect, annotate
from preprocessing import InvalidImageError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image'); parser.add_argument('--output')
    args = parser.parse_args()
    try:
        if args.output and Path(args.image).resolve() == Path(args.output).resolve():
            raise ValueError('Output must not overwrite input')
        result = detect(args.image)
        if args.output: annotate(args.image, result).save(args.output)
        print(json.dumps(result))
    except (FileNotFoundError, InvalidImageError, OSError, ValueError) as exc:
        print(str(exc).replace('\n', ' '), file=sys.stderr); return 1
    return 0

if __name__ == '__main__': sys.exit(main())
