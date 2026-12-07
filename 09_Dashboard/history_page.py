import streamlit as st
import history
from ui import hero


def render():
    hero('Prediction history', 'Review predictions made in this browser session.')
    st.info('History is per browser session and can disappear on refresh, reconnection or server restart.')
    search = st.text_input('Search history', help='Search any displayed field.')
    mode = st.selectbox('Mode', ['All', 'Single', 'Multi-object'])
    status = st.selectbox('Status', ['All', 'ok', 'no_object', 'error'])
    frame = history.filtered(st.session_state, search, mode, status)
    if frame.empty:
        st.info('No history entries match these filters.')
    else:
        st.dataframe(frame, hide_index=True, placeholder='—')
        st.caption('The CSV contains the filtered view.')
        st.download_button('Download filtered history CSV', history.csv_bytes(frame), 'history.csv', 'text/csv')
    if st.checkbox('Confirm clearing history'):
        if st.button('Clear History'):
            history.clear(st.session_state)
            st.rerun()


if __name__ == '__main__': render()
