# CESAW

59,934 tasks carrying both a realized time and a planner estimate, across 39 projects,
10 teams, 245 people and 4 organizations, 2008 to 2017. Produced by
`notebooks/06_cesaw_final_run.ipynb`, 10 repeats at 200 trees.

## Tasks with no known organization are excluded

389 tasks belong to projects absent from the organization table. They are dropped from
the experiment entirely, not only from the test folds. Keeping them in the fitting set of
a leave-one-organization-out fold would make it impossible to show that training is free
of the held-out company.

## Identifier coding

`person_key` and `team_key` are encoded **categorically**. Treating them as numeric
columns imposes an ordering the identifiers do not carry, and it is the single largest
implementation choice affecting the cross-company result:

| Split, model arm | Numeric | Categorical |
|---|---|---|
| random | 90.04 | 90.13 |
| grouped-project | 85.73 | 87.10 |
| grouped-org | 55.67 | 72.14 |
| temporal | 85.56 | 87.84 |

On the cross-company fold the difference is 16.5 points, and the worst organization moves
from 40.50% to 62.07%. The expert arm is identical under both codings, at 90.06%, because
it uses no features. `cesaw_main_numeric.csv` holds the numeric run at identical settings.

## Headline

| Split | expert | model | model+expert |
|---|---|---|---|
| random | 89.99 | 90.13 | 89.83 |
| grouped-project | 90.38 | 87.10 | 87.64 |
| grouped-org | 90.06 | **72.14** | 84.71 |
| temporal | 90.30 | 87.84 | 87.98 |

The expert arm stays within half a point of nominal under every protocol. The model arm
degrades as the held-out unit becomes less like the training data, reaching 72.14% when an
entire organization is held out, with a worst fold of 62.07%. A gap of 18 points to the
expert arm remains under the better coding.

## grouped-org is leave-one-organization-out

One fold per organization, each holding out an entire company: A 28,434 tasks, C 16,685,
B 8,788, D 6,027. Report `cov_min` and `cov_max` for this split; a standard deviation over
four folds of very unequal size is not meaningful.

## Reproducing

```bash
python experiments_cesaw.py --data <datasets> --repeats 10 --trees 200 \
    --id-coding categorical --out <dir>
```

The output directory records its configuration and refuses to mix settings, so a run at
one setting cannot inherit cells produced at another. About two hours.
