"""Checks the real-sketch evaluator's bookkeeping, not detection quality."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '08_Detection'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_Classification'))
import evaluate_real


class EvaluateRealTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pages = Path(temp.name) / 'pages'
        self.output = Path(temp.name) / 'results'
        self.pages.mkdir()

    def labels(self, *rows):
        with (self.pages / 'labels.csv').open('w', newline='') as f:
            csv.writer(f).writerows([('filename', 'expected'), *rows])

    def test_successes_and_failures_are_both_recorded(self):
        Image.new('L', (200, 200), 255).save(self.pages / 'blank.png')
        (self.pages / 'broken.png').write_bytes(b'not an image')
        self.labels(('blank.png', ''), ('broken.png', 'cat:1'), ('absent.png', 'dog:2'))
        summary = evaluate_real.evaluate(self.pages, self.output)
        self.assertEqual(summary['pages'], 3)
        self.assertEqual(summary['pages_with_errors'], 2)
        self.assertEqual(summary['pages_with_exact_per_class_counts'], 1)
        self.assertEqual(summary['failed_pages'], ['broken.png', 'absent.png'])
        with (self.output / 'results.csv').open() as f:
            self.assertEqual([r['status'] for r in csv.DictReader(f)], ['no_object', 'error', 'error'])

    def test_ground_truth_boxes_separate_the_failure_kinds(self):
        def obj(name, *box):
            return {'class_name': name, 'box': list(box)}
        truth = [obj('cat', 0, 0, 100, 100), obj('dog', 200, 0, 300, 100),
                 obj('car', 400, 0, 500, 100), obj('fish', 600, 0, 700, 100)]
        predicted = [obj('cat', 0, 0, 100, 100), obj('cat', 200, 0, 300, 100),
                     obj('car', 460, 0, 560, 100), obj('tree', 900, 0, 950, 50)]
        outcome = evaluate_real.compare_boxes(truth, predicted)
        self.assertEqual([outcome[k] for k in evaluate_real.BOX_FIELDS], [2, 1, 1, 1, 1])

    def test_boxes_must_agree_with_labels(self):
        Image.new('L', (200, 200), 255).save(self.pages / 'blank.png')
        self.labels(('blank.png', 'cat:1'))
        (self.pages / 'boxes.csv').write_text('filename,class,x1,y1,x2,y2\nblank.png,dog,1,1,9,9\n')
        with self.assertRaisesRegex(ValueError, 'disagree'):
            evaluate_real.evaluate(self.pages, self.output)

    def test_bad_or_incomplete_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_real.parse_expected('horse:1')
        Image.new('L', (20, 20), 255).save(self.pages / 'extra.png')
        self.labels(('other.png', 'cat:1'))
        with self.assertRaisesRegex(ValueError, 'extra.png'):
            evaluate_real.evaluate(self.pages, self.output)


if __name__ == '__main__':
    unittest.main()
