import hashlib
import streamlit as st
import batch
import history
from ui import hero


def render():
    hero('Batch prediction', 'Classify several sketches or detect objects in several pages.')
    st.caption('Scores are raw SVM decision scores, not probabilities.')
    mode = st.radio('Prediction mode', ['Single', 'Multi-object'], horizontal=True, help='Multi-object detects separate sketches on each page.')
    uploads = st.file_uploader('Upload images', type=['png', 'jpg', 'jpeg', 'bmp', 'webp'], accept_multiple_files=True, help='Up to 50 single or 20 multi-object files; 10 MB each and 100 MB total.')
    files = [(f.name, f.getvalue()) for f in uploads]
    signature = (mode, tuple((name, hashlib.sha256(content).hexdigest()) for name, content in files))
    if st.button('Run batch', disabled=not files):
        try:
            batch.validate_batch(files, mode)
            bar = st.progress(0, text='Processing images…')
            with st.spinner('Running batch…'):
                images, objects, records = batch.run(files, mode, bar.progress)
            for name, result, status in records:
                history.add(st.session_state, name, mode, result, status)
            st.session_state['batch_result'] = (signature, images, objects)
            bar.empty()
            st.success('Batch complete.')
        except ValueError as exc:
            st.error(str(exc))
    saved = st.session_state.get('batch_result')
    if saved and saved[0] == signature:
        _, images, objects = saved
        st.dataframe(images, hide_index=True, placeholder='—')
        st.download_button('Download image results CSV', history.csv_bytes(images), 'batch_images.csv', 'text/csv')
        if mode == 'Multi-object':
            st.subheader('Detected objects')
            st.dataframe(objects, hide_index=True, placeholder='—')
            st.download_button('Download object results CSV', history.csv_bytes(objects), 'batch_objects.csv', 'text/csv')
    elif not files:
        st.info('Choose images, then select Run batch.')


if __name__ == '__main__': render()
