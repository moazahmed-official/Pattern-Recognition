import logging

import altair as alt
import pandas as pd
import streamlit as st

import data_access as data
from ui import error, hero, stat_card

logger = logging.getLogger(__name__)
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1']
METRIC_COLORS = ['#0b3c5d', '#176b87', '#4fa3b8', '#a9d3de']


def render():
    hero('Model comparison', 'Compare saved classifiers on the same test images using HOG features.')
    with st.expander('About these results'):
        st.markdown('''- Precision, recall and F1 are macro averaged. The balanced test split has 300 images per class (2,400 total).
- All four models were fitted on train + validation (13,600 rows).
- The test split was looked at repeatedly during the project, so results are indicative.
- The initial training split contained 11,200 rows.''')
    results = {}
    with st.spinner('Evaluating available saved models…'):
        for name, stem in data.MODELS.items():
            try:
                results[name] = data.comparison(name)
            except Exception as exc:
                logger.error('Model %s unavailable', name, exc_info=True)
                relative = f'03_Classification/{stem}_model.joblib'
                if isinstance(exc, FileNotFoundError):
                    missing = data.path(relative)
                    if missing.exists() and exc.filename:
                        try:
                            relative = data.Path(exc.filename).relative_to(data.BASE_DIR).as_posix()
                        except ValueError:
                            relative = 'required artifact'
                st.warning(f'{name} unavailable: {relative} could not be loaded.')
                if name == 'Random Forest' and not data.path(relative).exists():
                    st.caption('The Random Forest model exceeds GitHub’s size limit and is not in Git.')
                if not data.path(f'03_Classification/{stem}_model.joblib').exists():
                    try:
                        report = data.saved_report(name)
                        if report:
                            st.caption(f'Accuracy {report[0]:.4f}; weighted F1 {report[1]:.4f} — from saved report, not recomputed; precision/recall unavailable. Excluded from charts and best-model choice.')
                    except Exception:
                        logger.exception('Could not read saved report')
    if not results:
        st.info('No model results are available. Check the model and test feature files.')
        return
    rows = []
    for name, result in results.items():
        agree = (abs(result['accuracy'] - result['saved_accuracy']) < 1e-8 and
                 abs(result['weighted_f1'] - result['saved_weighted_f1']) < 1e-8)
        rows.append({'Model': name, 'Accuracy': result['accuracy'], 'Precision': result['precision'],
                     'Recall': result['recall'], 'F1': result['f1'], 'Saved values agree': 'Yes' if agree else 'No'})
    frame = pd.DataFrame(rows)
    st.dataframe(frame.style.format({key: '{:.4f}' for key in ('Accuracy', 'Precision', 'Recall', 'F1')}), hide_index=True)
    st.caption('Saved-value check compares recomputed accuracy and weighted F1 with values stored in each model file.')
    best = max(results, key=lambda name: results[name]['f1'])
    stat_card('Best available model by macro F1', best, f"Macro F1 {results[best]['f1']:.4f}")
    chart_data = frame.melt(id_vars='Model', value_vars=METRICS,
                            var_name='Metric', value_name='Score')
    chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X('Model:N', title=None,
                # One word per line keeps every model name visible on narrow screens.
                axis=alt.Axis(labelAngle=0, labelOverlap=False, labelExpr="split(datum.label, ' ')")),
        xOffset=alt.XOffset('Metric:N', sort=METRICS),
        y=alt.Y('Score:Q', scale=alt.Scale(domain=[0, 1])),
        color=alt.Color('Metric:N', sort=METRICS,
                        scale=alt.Scale(domain=METRICS, range=METRIC_COLORS)),
        tooltip=['Model', 'Metric', alt.Tooltip('Score:Q', format='.4f')],
    ).properties(height=360)
    st.altair_chart(chart, width='stretch')
    name = st.selectbox('Confusion matrix model', list(results), index=list(results).index(best))
    try:
        names = data.overview()[0]
        matrix = results[name]['matrix']
        cells = pd.DataFrame([{'Actual': actual, 'Predicted': predicted, 'Count': int(matrix[i, j])}
                              for i, actual in enumerate(names) for j, predicted in enumerate(names)])
        base = alt.Chart(cells).encode(x=alt.X('Predicted:N', sort=names), y=alt.Y('Actual:N', sort=names))
        rectangles = base.mark_rect().encode(color=alt.Color('Count:Q', scale=alt.Scale(scheme='blues')),
                                             tooltip=['Actual', 'Predicted', 'Count'])
        labels = base.mark_text().encode(text='Count:Q', color=alt.condition('datum.Count > 150', alt.value('white'), alt.value('#182c3a')))
        st.altair_chart((rectangles + labels).properties(height=420), width='stretch')
        st.subheader('Per-class metrics')
        st.dataframe(results[name]['per_class'].style.format({'Precision': '{:.4f}', 'Recall': '{:.4f}', 'F1': '{:.4f}'}), hide_index=True)
    except Exception as exc:
        error(exc)


if __name__ == '__main__':
    render()
