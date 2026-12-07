"""Evaluate detection on hand-drawn pages supplied by a person.

The folder holds the page images and a labels.csv with the columns
``filename,expected``; ``expected`` looks like ``cat:2;tree:1``.
Without ground-truth boxes only counts are compared, so check the annotated
images by eye. An optional boxes.csv (``filename,class,x1,y1,x2,y2`` in image
pixels) adds per-box matching: a match needs IoU >= 0.5.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from detector import annotate, detect
from evaluate import iou, match
from inference import load_model

NAMES = json.loads((Path(__file__).resolve().parents[1] / '01_Data_Preparation/class_names.json').read_text())
IMAGE_TYPES = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
FIELDS = ['filename', 'status', 'expected', 'detected', 'expected_total', 'detected_total',
          'count_exact', 'classes_exact', 'matched', 'wrong_class', 'poorly_localised', 'missed', 'extra',
          'annotated', 'error', 'box_review']
BOX_FIELDS = ['matched', 'wrong_class', 'poorly_localised', 'missed', 'extra']


def parse_expected(text):
    counts = dict.fromkeys(NAMES, 0)
    for part in filter(None, (p.strip() for p in text.split(';'))):
        name, _, number = part.partition(':')
        name = name.strip().lower()
        if name not in counts or not number.strip().isdigit():
            raise ValueError(f'Bad label "{part}". Use class:count with classes {", ".join(NAMES)}.')
        counts[name] += int(number)
    return counts


def describe(counts):
    return ';'.join(f'{name}:{count}' for name, count in counts.items() if count)


def read_labels(folder):
    with (folder / 'labels.csv').open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'filename', 'expected'} <= set(reader.fieldnames or []):
            raise ValueError('labels.csv needs the columns filename,expected.')
        labels = [(row['filename'].strip(), parse_expected(row['expected'] or '')) for row in reader]
    names = [name for name, _ in labels]
    if not names or len(names) != len(set(names)):
        raise ValueError('labels.csv must list at least one page and no page twice.')
    unlabelled = sorted(p.name for p in folder.iterdir()
                        if p.suffix.lower() in IMAGE_TYPES and p.name not in names)
    if unlabelled:
        raise ValueError(f'Images missing from labels.csv: {", ".join(unlabelled)}')
    return labels


def read_boxes(folder, labels):
    """Return {filename: truth boxes}; empty when there is no boxes.csv."""
    if not (folder / 'boxes.csv').exists():
        return {}
    boxes = {}
    with (folder / 'boxes.csv').open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'filename', 'class', 'x1', 'y1', 'x2', 'y2'} <= set(reader.fieldnames or []):
            raise ValueError('boxes.csv needs the columns filename,class,x1,y1,x2,y2.')
        for row in reader:
            name, label = row['filename'].strip(), row['class'].strip().lower()
            try:
                box = [int(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]
            except (TypeError, ValueError):
                raise ValueError(f'boxes.csv: coordinates for {name} must be whole numbers.') from None
            if label not in NAMES or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f'boxes.csv: bad class or box for {name}.')
            boxes.setdefault(name, []).append({'class_name': label, 'box': box})
    expected = dict(labels)
    for name, truth in boxes.items():
        counts = {n: sum(o['class_name'] == n for o in truth) for n in NAMES}
        if counts != expected.get(name):
            raise ValueError(f'boxes.csv and labels.csv disagree for {name}.')
    return boxes


def compare_boxes(truth, predicted):
    """Count box outcomes. A near miss (IoU 0.1 to 0.5) is poor localisation."""
    pairs = match(truth, predicted)
    rest_truth = [t for i, t in enumerate(truth) if i not in {i for i, _ in pairs}]
    rest_predicted = [p for j, p in enumerate(predicted) if j not in {j for _, j in pairs}]
    near = match(rest_truth, rest_predicted, threshold=.1)
    return dict(
        matched=len(pairs),
        wrong_class=sum(truth[i]['class_name'] != predicted[j]['class_name'] for i, j in pairs),
        poorly_localised=len(near),
        missed=len(rest_truth) - len(near),
        extra=len(rest_predicted) - len(near),
        near_ious=[round(iou(rest_truth[i]['box'], rest_predicted[j]['box']), 2) for i, j in near],
    )


def evaluate(folder, output):
    folder, output = Path(folder), Path(output)
    labels = read_labels(folder)
    boxes = read_boxes(folder, labels)
    if output.resolve() == folder.resolve():
        raise ValueError('The output folder must differ from the input folder.')
    output.mkdir(parents=True, exist_ok=True)
    load_model()  # A missing model must stop the run, not count as page failures.
    rows = []
    for number, (name, expected) in enumerate(labels, 1):
        row = dict.fromkeys(FIELDS, '')
        row.update(filename=name, expected=describe(expected), expected_total=sum(expected.values()),
                   count_exact=False, classes_exact=False)
        try:
            result = detect(folder / name)
            detected = result['counts_per_class']
            annotated = f'{number:02d}_{Path(name).stem}.png'
            annotate(folder / name, result).save(output / annotated)
            row.update(status=result['status'], detected=describe(detected),
                       detected_total=result['count'], annotated=annotated,
                       count_exact=result['count'] == row['expected_total'],
                       classes_exact=all(detected.get(n, 0) == expected[n] for n in NAMES))
            if name in boxes or (boxes and not row['expected_total']):
                outcome = compare_boxes(boxes.get(name, []), result['objects'])
                row.update({key: outcome[key] for key in BOX_FIELDS})
        except (OSError, ValueError) as exc:
            row.update(status='error', error=type(exc).__name__)
        rows.append(row)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'data': 'user-supplied pages (not the synthetic benchmark)',
        'pages': len(rows),
        'pages_with_errors': sum(r['status'] == 'error' for r in rows),
        'pages_with_exact_total_count': sum(r['count_exact'] for r in rows),
        'pages_with_exact_per_class_counts': sum(r['classes_exact'] for r in rows),
        'failed_pages': [r['filename'] for r in rows if not r['classes_exact']],
    }
    boxed = [r for r in rows if r['matched'] != '']
    if boxed:
        summary['box_results'] = {'pages_with_ground_truth_boxes': len(boxed),
                                  **{key: sum(r[key] for r in boxed) for key in BOX_FIELDS}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folder', help='folder with page images and labels.csv')
    parser.add_argument('--output', required=True, help='folder for results')
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.folder, args.output), indent=2))
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
