"""Session-only prediction history and safe CSV export."""
from datetime import datetime, timezone
import pandas as pd

COLUMNS = ['Timestamp (UTC)', 'Filename', 'Mode', 'Classifier', 'Prediction', 'Total objects', 'Status']


def add(state, filename, mode, result=None, status=None, key=None, classifier='RBF SVM'):
    seen = state.setdefault('history_seen', [])
    if key is not None and key in seen:
        return
    if key is not None:
        seen.append(key)
        del seen[:-500]
    result = result or {}
    summary = result.get('predicted_class') or ', '.join(
        f'{name} x{count}' for name, count in result.get('counts_per_class', {}).items() if count)
    entries = state.setdefault('history_entries', [])
    entries.append(dict(zip(COLUMNS, [datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'), filename, mode, classifier,
                                       summary, result.get('count'), status or result.get('status', 'error')])))
    del entries[:-200]


def clear(state):
    state['history_entries'] = []  # Keep seen keys so a displayed upload stays cleared.


def filtered(state, search='', mode='All', status='All'):
    frame = pd.DataFrame(state.get('history_entries', []), columns=COLUMNS)
    frame['Total objects'] = frame['Total objects'].astype('Int64')
    if search:
        frame = frame[frame.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)]
    if mode != 'All': frame = frame[frame['Mode'] == mode]
    if status != 'All': frame = frame[frame['Status'] == status]
    return frame


def csv_bytes(frame):
    def safe(value):
        if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
            return "'" + value
        return value
    exported = frame.map(safe)
    for column in frame.columns:
        if str(frame[column].dtype) == 'Int64':
            exported[column] = exported[column].astype('Int64')
    return exported.to_csv(index=False).encode('utf-8')
