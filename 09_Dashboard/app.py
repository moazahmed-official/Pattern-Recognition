import streamlit as st
from ui import setup

st.set_page_config(page_title='Sketch recognition', page_icon='✏️', layout='wide')
setup()
page = st.navigation([st.Page('overview_page.py', title='Overview', default=True), st.Page('prediction_page.py', title='Image Prediction'), st.Page('comparison_page.py', title='Model Comparison'), st.Page('clustering_page.py', title='K-Means Clustering')])
page.run()
