import html

import streamlit as st

import data_access as data
from ui import badge, chips, error, hero, section_card, stat_card


def render():
    hero('Sketch recognition', 'Explore how the project recognizes hand-drawn sketches and groups similar drawings.')
    try:
        with st.spinner('Reading project artifacts…'):
            names, metadata, sizes, artifacts = data.overview()
        st.subheader('Sketch classes')
        chips(names)
        st.subheader('Dataset splits')
        for column, (name, size) in zip(st.columns(3), sizes.items()):
            with column:
                stat_card({'train': 'Training', 'val': 'Validation', 'test': 'Test'}[name], f'{size:,}')
        st.subheader('Selected model')
        values = [('Algorithm', metadata['algorithm']), ('Features', metadata['feature_type']),
                  ('Test accuracy', f"{metadata['test_accuracy']:.4f}"),
                  ('Test macro F1', f"{metadata['test_macro_f1']:.4f}")]
        for column, (label, value) in zip(st.columns(4), values):
            with column:
                stat_card(label, value)
        st.subheader('Explore the project')
        descriptions = [('Image prediction', 'Classify a sketch or detect several.'),
                        ('Feature visualization', 'See the exact preprocessing and HOG features.'),
                        ('Batch prediction', 'Process multiple images and export results.'),
                        ('Prediction history', 'Review this session’s predictions.'),
                        ('Model comparison', 'Compare saved classifiers on test data.'),
                        ('K-Means clustering', 'Explore clusters and feature spaces.')]
        for start in range(0, len(descriptions), 3):
            for column, (title, description) in zip(st.columns(3), descriptions[start:start + 3]):
                with column:
                    section_card(title, description)
        available = sum(artifacts.values())
        with st.expander(f'Artifact availability · {available} of {len(artifacts)} available'):
            for name, present in artifacts.items():
                st.markdown(f'{html.escape(name)} &nbsp; {badge(present)}', unsafe_allow_html=True)
    except Exception as exc:
        error(exc)


if __name__ == '__main__':
    render()
