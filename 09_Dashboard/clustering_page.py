import altair as alt
import streamlit as st

import data_access as data
from ui import error, hero, stat_card

CLUSTER_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
    '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#003f5c', '#b13e89',
]


def cluster_scale(k):
    """Keep numeric IDs in numeric order and colors stable across splits."""
    return alt.Scale(domain=list(range(k)), range=CLUSTER_COLORS[:k])


def render():
    hero('K-Means clustering', 'Explore how sketches group together using different feature representations.')
    st.caption('Cluster IDs are arbitrary, not class labels. Clustering metrics are not classification accuracy. PCA is only a visualization.')
    left, right = st.columns(2)
    with left:
        feature = st.selectbox('Features', ['Pixel', 'HOG', 'Shape'])
    with right:
        split = st.selectbox('Plot split', ['test', 'validation'])
    try:
        with st.spinner('Preparing the cluster view…'):
            result = data.clusters(feature, 'val' if split == 'validation' else split)
        metrics = result['metrics'].query('Feature == @feature').iloc[0]
        st.subheader('Saved metrics · test split')
        st.caption('These cards describe the test split even when the plot shows validation.')
        values = [('Selected K', str(result['k']), 'Saved model'),
                  ('Silhouette', f"{metrics['Test_Silhouette']:.4f}", 'Higher is better'),
                  ('Davies–Bouldin', f"{metrics['Test_Davies_Bouldin']:.4f}", 'Lower is better'),
                  ('ARI', f"{metrics['Test_ARI']:.4f}", 'Higher is better')]
        for column, (label, value, detail) in zip(st.columns(4), values):
            with column:
                stat_card(label, value, detail)
        st.caption(f"Saved metrics CSV K: {int(metrics['Best_K'])}; {'matches' if int(metrics['Best_K']) == result['k'] else 'does not match'} the model. Test silhouette uses 1,500 samples, seed 42. K was chosen by validation silhouette.")
        sweep = result['sweep'].query('Feature == @feature')
        st.subheader('Validation K sweep')
        metric = st.selectbox('Validation metric', ['Silhouette', 'Davies_Bouldin', 'ARI'])
        base = alt.Chart(sweep).encode(
            x=alt.X('K:Q', axis=alt.Axis(values=[4, 6, 8, 10, 12], format='d')),
            y=alt.Y(f'{metric}:Q', title=f'Validation {metric.replace("_", " ")}'),
        )
        line = base.mark_line(point=True).encode(tooltip=['K', metric])
        selected = base.transform_filter(alt.datum.K == result['k']).mark_point(
            filled=True, size=180, color='#d62728')
        st.altair_chart(line + selected, width='stretch')
        st.subheader('PCA cluster view')
        st.caption(f"{split.title()} split: a reproducible sample of {len(result['points']):,} points (seed 42). PCA was fitted on scaled training features only. Explained variance: PC1 {result['variance'][0]:.4f}, PC2 {result['variance'][1]:.4f}.")
        chart = alt.Chart(result['points']).mark_circle(size=35, opacity=.7).encode(
            x='PC1:Q', y='PC2:Q',
            color=alt.Color('Cluster:O', scale=cluster_scale(result['k']),
                            sort=list(range(result['k'])),
                            legend=alt.Legend(title='Cluster', labelExpr="'Cluster ' + datum.label")),
            tooltip=['Cluster:O', 'PC1:Q', 'PC2:Q'],
        ).interactive()
        st.altair_chart(chart, width='stretch')
    except Exception as exc:
        error(exc)


if __name__ == '__main__':
    render()
