"""Local Streamlit AppTest smoke test; requires Streamlit installed."""
from streamlit.testing.v1 import AppTest
from src.model_loader import PROJECT_ROOT


def check(at, name):
    errors = [str(x.value) for x in at.error] + [str(x.value) for x in at.exception]
    if errors:
        raise AssertionError(f'{name}: {errors}')
    print(f'{name}: PASS')


def main():
    at=AppTest.from_file(str(PROJECT_ROOT/'app.py'), default_timeout=180).run()
    check(at,'Overview')
    assert any('93 / 100' in str(m.value) for m in at.metric), 'Unexpected fleet coverage'
    for page in ['Anomaly Detection','Clustering','Explainable AI','Model Performance','Data Explorer']:
        at.sidebar.radio[0].set_value(page).run()
        check(at,page)
    at.sidebar.radio[0].set_value('Anomaly Detection').run()
    at.sidebar.selectbox[0].set_value('Isolation Forest').run()
    check(at,'Switch anomaly model')
    at.sidebar.radio[0].set_value('Clustering').run()
    at.sidebar.selectbox[1].set_value(('VAE','Fuzzy C-Means')).run()
    check(at,'Switch fuzzy clustering model')
    print('ALL STREAMLIT PAGE CHECKS PASSED')

if __name__=='__main__': main()
