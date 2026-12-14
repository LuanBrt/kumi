import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import openml, sdm, torch

from kumi import KumiTabular
from openml.tasks import TaskType
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, log_loss

SEED = 42
SUITE = 99
KUMI = 'checkpoints/kumi-small-stage3-sdm.pt'

def load_openml_dataset(tid):
    task = openml.tasks.get_task(tid)
    X, y, _, _ = task.get_dataset().get_data(target=task.target_name)
    return X, LabelEncoder().fit_transform(y)

def tabular(model, train, test, num_classes):

    with torch.no_grad():
        out = model(
            x_context=train.drop_columns('target'),
            y_context=train['target'],
            x_query=test.drop_columns('target'),
            num_estimators=8,
            generator=torch.Generator('cpu').manual_seed(SEED),
        )

    prob = np.zeros((len(test), num_classes))
    prob[:, [int(c) for c in out.columns["numerical"]]] = out.numerical.float().numpy()
    return prob

def evaluate(y_true, prob, num_classes):
    f1 = f1_score(y_true, prob.argmax(1), labels=range(num_classes), average='macro')
    loss = log_loss(y_true, prob, labels=range(num_classes))
    return f'{f1:.4f}/{loss:.4f}'

def main():

    suite = openml.study.get_suite(SUITE)
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format='dataframe')
    tasks = tasks[tasks['ttid'] == TaskType.SUPERVISED_CLASSIFICATION]

    kumi = KumiTabular(KUMI, size='small', device='cpu')
    kumo = sdm.models.KumoTabular('classification', size='small', device='cpu')

    rows = []
    for tid, name in zip(tasks['tid'], tasks['name']):

        try:

            X, y = load_openml_dataset(tid)
            df = X.assign(target=y)

            num_classes = len(np.unique(y))
            if num_classes > 10:
                continue

            train, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)

            table = sdm.TableTensor.from_pandas(
                df=df,
                stypes=sdm.infer_stypes(df, overrides={'target': 'categorical'}),
                device='cpu',
            )

            train_table, test_table = table[torch.as_tensor(train)], table[torch.as_tensor(test)]

            kumi_prob = tabular(kumi, train_table, test_table, num_classes)
            kumo_prob = tabular(kumo, train_table, test_table, num_classes)

            row = {
                'dataset': name,
                'kumi': evaluate(y[test], kumi_prob, num_classes),
                'kumo': evaluate(y[test], kumo_prob, num_classes)
            }

            print(f'{name}: kumi={row["kumi"]} kumo={row["kumo"]}')
            rows.append(row)
        
        except Exception as e:
            print(f'{name}: skipped ({type(e).__name__}: {e})')

    results = pd.DataFrame(rows)
    results.to_csv('results.csv', index=False)

if __name__ == "__main__":
    main()