import io
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import data_access as data
from preprocessing import prepare_image, hog_visualization
from ui import error, hero, stat_card


def display_image(image, nearest=False):
    """Fit each stage inside an equally sized, bordered display."""
    image = image.convert('RGB')
    image.thumbnail((264, 264), Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (280, 280), '#d6dce1')
    canvas.paste(image, ((280 - image.width) // 2, (280 - image.height) // 2))
    return canvas


def stage(title, image, caption, explanation, nearest=False):
    st.markdown(f'**{title}**')
    st.image(display_image(image, nearest), caption=caption, width=280)
    st.caption(explanation)


def render():
    hero('Feature visualization', 'Follow the actual image preparation and HOG features used by the classifier.')
    mode = st.radio('Sketch source', ['Single', 'Multi-object'], horizontal=True, help='Choose an isolated object from a multi-sketch page.')
    uploaded = st.file_uploader('Upload a sketch', type=['png', 'jpg', 'jpeg', 'bmp', 'webp'])
    if uploaded is None:
        st.info('Choose an image to explore its features.')
        return
    try:
        content = uploaded.getvalue()
        data.validate_image(content)
        source = io.BytesIO(content)
        if mode == 'Multi-object':
            cached = st.session_state.get('feature_detection')
            if cached is None or cached[0] != uploaded.file_id:
                crops = []
                with st.spinner('Detecting objects…'):
                    result = data.detector.detect(source, crops=crops)
                st.session_state['feature_detection'] = (uploaded.file_id, result, crops)
            else:
                _, result, crops = cached
            if not crops:
                st.info('No object detected. Try an image with visible sketch marks.')
                return
            page_col, select_col = st.columns(2)
            with page_col:
                st.image(data.annotate_objects(content, result), caption='Detected objects')
            with select_col:
                index = st.selectbox('Object', range(len(crops)), format_func=lambda i: f"#{i+1} · {result['objects'][i]['class_name']}")
            source = crops[index]
        trace = {}
        prepared = prepare_image(source, trace)
        if prepared is None:
            st.info('No object detected. Try an image with visible sketch marks.')
            return
        features, visual = hog_visualization(prepared)
        prediction = data.inference.classify_features(features.reshape(1, -1))
        stat_card('Predicted class', prediction['predicted_class'])
        original = ImageOps.exif_transpose(trace['image'])
        mask = Image.fromarray(trace['mask'].astype(np.uint8) * 255)
        first = st.columns(3)
        with first[0]:
            stage('1 · Original', original, 'Image passed to preprocessing', 'Your upload.' if mode == 'Single' else 'The isolated crop made by the detector.')
        with first[1]:
            stage('2 · Ink mask', mask, 'White pixels mark foreground ink', 'The mask separates ink from the background.', True)
        with first[2]:
            if trace['unchanged']:
                st.markdown('**3 · Crop**')
                st.info('Already prepared at 28×28; used unchanged, so no crop was made.')
            else:
                stage('3 · Crop', trace['crop'], f"Bounds: {trace['bounds']} (left, top, right, bottom)",
                      'Padding may extend past the image edge; those areas are filled white.')
        second = st.columns(3)
        with second[0]:
            stage('4 · 28×28 input', Image.fromarray(prepared).resize((264, 264), Image.Resampling.NEAREST),
                  'Classifier image', 'The drawing is resized and centered on a white canvas.', True)
        with second[1]:
            stage('5 · HOG', Image.fromarray(visual), 'Edge directions in each of the 4×4 cells',
                  'Each line follows an edge direction; brighter means stronger.')
        st.subheader('HOG features')
        st.write('The 324 values are 3×3 blocks × 2×2 cells × 9 orientations. The picture is drawn from these same L2-Hys normalised values; where blocks overlap, a cell’s values are averaged.')
        st.write(f'Length: {len(features)} · Orientations: 9 · Pixels per cell: 7×7 · Cells per block: 2×2 · Normalization: L2-Hys')
        st.write(f'Min: {features.min():.6f} · Max: {features.max():.6f} · Mean: {features.mean():.6f} · Nonzero: {np.count_nonzero(features)}')
        with st.expander('Feature values'):
            st.dataframe({'Feature': np.arange(len(features)), 'Value': features}, hide_index=True)
    except Exception as exc:
        error(exc)


if __name__ == '__main__': render()
