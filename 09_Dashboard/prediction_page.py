import io

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

import data_access as data
import history
from ui import error, hero, stat_card


def render():
    hero('Image prediction', 'Upload a sketch to classify one drawing or detect several drawings on a page.')
    mode = st.radio('Prediction mode', ['Single', 'Multi-object'], horizontal=True)
    classifier = st.selectbox('Classifier', ['RBF SVM', 'RBF SVM (calibrated)', 'KNN', 'Linear SVM', 'Random Forest']) if mode == 'Single' else 'RBF SVM'
    if mode == 'Multi-object':
        st.caption('Multi-object uses RBF SVM.')
        st.info('Overlapping or touching sketches may be detected or counted incorrectly. '
                'Sketches with large separate parts may split. Leave visible space between '
                'sketches. Any mark gets one of the eight classes; there is no unknown class.')
    uploaded = st.file_uploader('Upload an image', type=['png', 'jpg', 'jpeg', 'bmp', 'webp'])
    if uploaded is None:
        st.info('Choose an image to see a prediction.')
        return
    try:
        content = uploaded.getvalue()
        with st.spinner('Analyzing your image…'):
            key = (uploaded.file_id, mode, classifier)
            cached = st.session_state.get('latest_prediction')
            if cached and cached[0] == key:
                result, annotated = cached[1:]
            else:
                result, annotated = (data.predict_classifier(content, classifier), None) if mode == 'Single' else data.predict(content, mode)
                st.session_state['latest_prediction'] = (key, result, annotated)
        history.add(st.session_state, uploaded.name, mode, result, key=key, classifier=classifier)
        # Detected pages need more room so their boxes and labels stay readable.
        image_column, result_column = st.columns([3, 2] if annotated else [1, 1])
        with image_column:
            with Image.open(io.BytesIO(annotated if annotated else content)) as image:
                preview = ImageOps.exif_transpose(image).copy()
                preview.thumbnail((700, 650))
            with st.container(border=True):
                st.image(preview, caption='Detected sketches' if annotated else 'Uploaded sketch',
                         width='stretch' if annotated else 'content')
        with result_column:
            if result['status'] == 'no_object':
                st.info('No object detected. Try an image with visible sketch marks.')
                return
            if mode == 'Single':
                stat_card('Predicted class', result['predicted_class'])
                table = pd.DataFrame(result['top3'])[['class_name', 'score']]
                if result['score_type'] == 'probability':
                    st.write(f"Predicted probability: {result['top3'][0]['score']:.1%}")
                    if classifier == 'RBF SVM (calibrated)':
                        st.caption('Sigmoid calibration uses a separate model whose class may differ from the original RBF SVM. The test split was reused.')
                        try:
                            metrics = data.read_json(data.stamp(data.path('05_Reports_and_Results/calibration_results.json')))
                            st.caption(f"Test log loss {metrics['log_loss']:.4f}; Brier {metrics['multiclass_brier_score']:.4f}; ECE {metrics['top_label_ece']:.4f}.")
                        except (OSError, ValueError, KeyError):
                            st.info('Calibration results file is unavailable.')
                    else:
                        st.caption('Model-estimated probabilities, not guaranteed calibrated confidence.' + (' KNN probabilities are neighbour vote shares.' if classifier == 'KNN' else ''))
                    table['score'] = table['score'].map(lambda value: f'{value:.1%}')
                    label = 'Probability'
                else:
                    st.write('Decision scores, not probabilities. The calibrated option gives probabilities.')
                    label = 'Decision score'
                st.dataframe(table.rename(columns={'class_name': 'Class', 'score': label}), hide_index=True)
                assignments = [(feature, data.upload_cluster(content, feature)[0]) for feature in ('Pixel', 'HOG', 'Shape')]
                st.caption('K-Means cluster IDs are not classes.')
                st.dataframe(pd.DataFrame(assignments, columns=['Features', 'Cluster']), hide_index=True)
            else:
                stat_card('Objects detected', result['count'])
                st.write('Counts by class')
                counts = sorted(result['counts_per_class'].items(), key=lambda item: (-item[1], item[0]))
                st.bar_chart(pd.DataFrame(counts, columns=['Class', 'Count']).set_index('Class'))
        # The object table sits below both columns so no column is cut off.
        if mode == 'Multi-object' and result['status'] != 'no_object':
            st.caption('Boxes use image coordinates. Scores are raw SVM decision scores.')
            rows = []
            for index, obj in enumerate(result['objects'], 1):
                x1, y1, x2, y2 = obj['box']
                rows.append({'#': index, 'Class': obj['class_name'], 'x1': x1, 'y1': y1,
                             'x2': x2, 'y2': y2, 'Top score': obj['top3'][0]['score']})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
    except Exception as exc:
        history.add(st.session_state, uploaded.name, mode, status='error', key=(uploaded.file_id, mode, classifier), classifier=classifier)
        error(exc)


if __name__ == '__main__':
    render()
