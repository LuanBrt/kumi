import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import openml, sdm, torch

from kumi import KumiTabular
from openml.tasks import TaskType
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss

SEED = 42
SUITE = 99
MAX_CONTEXT = 1000
MAX_TEST = 1000
KUMI = 'kumi-small-stage2-sdm.pt'

def load_openml_dataset(tid):
    task = openml.tasks.get_task(tid)
    X, y, _, _ = task.get_dataset().get_data(target=task.target_name)
    X['target'] = LabelEncoder().fit_transform(y)
    return X

def tabular_predict(model, table, train, test, num_classes):

    train, test = torch.as_tensor(train), torch.as_tensor(test)

    with torch.no_grad():
        out = model(
            x_context=table[train].drop_columns('target'),
            y_context=table[train, 'target'],
            x_query=table[test].drop_columns('target'),
            num_estimators=8,
            generator=torch.Generator('cpu').manual_seed(SEED),
        )

    prob = np.zeros((len(test), num_classes))
    prob[:, [int(c) for c in out.columns["numerical"]]] = out.numerical.float().numpy()
    return prob

def split(y):
    idx = np.arange(len(y))
    train, test = train_test_split(idx, test_size=0.3, stratify=y, random_state=SEED)
    if len(train) > MAX_CONTEXT:
        train, _ = train_test_split(train, train_size=MAX_CONTEXT, stratify=y[train], random_state=SEED)
    if len(test) > MAX_TEST:
        test, _ = train_test_split(test, train_size=MAX_TEST, stratify=y[test], random_state=SEED)
    return train, test

def evaluate(y_true, prob, num_classes):
    acc = accuracy_score(y_true, prob.argmax(1))
    loss = log_loss(y_true, prob, labels=range(num_classes))
    return acc, loss

def main():

    suite = openml.study.get_suite(SUITE)
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format='dataframe')
    tasks = tasks[tasks['ttid'] == TaskType.SUPERVISED_CLASSIFICATION]

    tids = tasks['tid'].astype(int)
    names = tasks['name'].astype(str)

    kumi = KumiTabular(KUMI, size='small', device='cpu')
    kumo = sdm.models.KumoTabular('classification', size='small', device='cpu')

    rows = []
    for tid, name in zip(tids, names):

        try:

            df = load_openml_dataset(tid)
            y = df['target'].to_numpy()
            num_classes = len(np.unique(y))
        
            table = sdm.TableTensor.from_pandas(
                df=df,
                stypes=sdm.infer_stypes(df, overrides={'target': 'categorical'}),
                device='cpu',
            )
            
            train, test = split(y)

            kumi_prob = tabular_predict(kumi, table, train, test, num_classes)
            kumo_prob = tabular_predict(kumo, table, train, test, num_classes)

            rows.append(
                {'dataset': name, 
                'kumi': evaluate(y[test], kumi_prob, num_classes),
                'kumo': evaluate(y[test], kumo_prob, num_classes)
                }
            )
        except:
            pass

    results = pd.DataFrame(rows)
    results.to_csv('results.csv', index=False)

if __name__ == "__main__":
    main()