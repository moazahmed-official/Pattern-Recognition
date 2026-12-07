"""Batch computation without Streamlit UI."""
import io
import pandas as pd
import data_access as data
from ui import friendly_error

SINGLE_COLUMNS = ['Row', 'Filename', 'Status', 'Predicted class', 'Class 1', 'Score 1', 'Class 2', 'Score 2', 'Class 3', 'Score 3', 'Message']
IMAGE_COLUMNS = ['Row', 'Filename', 'Status', 'Total objects', 'Summary', 'Message']
OBJECT_COLUMNS = ['Row', 'Filename', 'Object #', 'Class', 'x1', 'y1', 'x2', 'y2', 'Top score']


def validate_batch(files, mode):
    if len(files) > (50 if mode == 'Single' else 20):
        raise ValueError(f'Too many files: {mode} allows at most {50 if mode == "Single" else 20}.')
    if sum(len(content) for _, content in files) > 100_000_000:
        raise ValueError('The batch must be at most 100 MB total.')


def run(files, mode, progress=None):
    validate_batch(files, mode)
    rows, objects, records = [], [], []
    for number, (name, content) in enumerate(files, 1):
        result, message = {}, ''
        try:
            if len(content) > 10 * 1024 * 1024:
                raise data.InvalidImageError('Image exceeds the 10 MB file limit.')
            data.validate_image(content)
            result = (data.inference.predict_image(io.BytesIO(content)) if mode == 'Single'
                      else data.detector.detect(io.BytesIO(content)))
            status = result['status']
            message = 'No object detected.' if status == 'no_object' else ''
        except Exception as exc:
            status, message = 'error', friendly_error(exc)
        records.append((name, result, status))
        if mode == 'Single':
            top = result.get('top3', [])
            ranked = [value for item in top for value in (item['class_name'], item['score'])]
            ranked += [None] * (6 - len(ranked))
            rows.append([number, name, status, result.get('predicted_class'), *ranked, message])
        else:
            summary = ', '.join(f'{k} x{v}' for k, v in result.get('counts_per_class', {}).items() if v)
            rows.append([number, name, status, result.get('count'), summary, message])
            for i, obj in enumerate(result.get('objects', []), 1):
                objects.append([number, name, i, obj['class_name'], *obj['box'], obj['top3'][0]['score']])
        if progress: progress(number / len(files))
    images = pd.DataFrame(rows, columns=SINGLE_COLUMNS if mode == 'Single' else IMAGE_COLUMNS)
    if mode == 'Multi-object':
        images['Total objects'] = images['Total objects'].astype('Int64')
    return images, pd.DataFrame(objects, columns=OBJECT_COLUMNS), records
