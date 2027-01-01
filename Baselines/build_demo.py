"""Bundle the three fitted seed-11 tree ensembles and validation features for offline use."""
import json
import base64
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import FEATURES, BASELINES, split_by_time, DATA_FILE, load_data

def build():
    root = Path(__file__).resolve().parent
    results = root / 'results'
    _, val, _ = split_by_time(load_data(DATA_FILE))
    # No label or outcome is supplied to a tree. The last two fields are used only for evaluation.
    rows = np.column_stack((val[FEATURES].values, val.Class.values,
                            np.rint(val.Amount.values * 100))).astype('<f4')
    models = {}
    for method in BASELINES:
        model = json.loads((results / 'models' / (method + '.json')).read_text())['learner']
        assert model['feature_names'] == FEATURES and model['objective']['name'] == 'binary:logistic'
        trees = model['gradient_booster']['model']['trees']
        assert all(max(t['split_type']) == 0 for t in trees)
        # A constant base margin per model has no effect on the score ranking.
        models[method] = [[[idx, value, left, right] for idx,value,left,right in zip(
            t['split_indices'], t['split_conditions'], t['left_children'], t['right_children']
        )] for t in trees]
    doc = (root / 'demo_template.html.in').read_text(encoding='utf-8')
    doc = doc.replace('@@TREES@@', json.dumps(models, separators=(',',':')))
    doc = doc.replace('@@RUNS@@', pd.read_csv(results/'runs.csv').to_json(orient='records'))
    doc = doc.replace('@@DATA@@', base64.b64encode(rows.tobytes()).decode('ascii'))
    (root.parent / 'Offline_demo.html').write_text(doc, encoding='utf-8')

if __name__ == '__main__':
    build()
