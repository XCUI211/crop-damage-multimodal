from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal

BASE = Path(__file__).resolve().parent
SOURCE = BASE.parent / 'aligned_validation_samples_era5.csv'
CLASSES = ['healthy', 'drought', 'weed']

def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1])
    return result

def stats(x):
    return dict(N=len(x), mean=x.mean(), median=x.median(), std=x.std(ddof=1), Q25=x.quantile(.25), Q75=x.quantile(.75), minimum=x.min(), maximum=x.max())

def main():
    assert not (BASE / 'pairwise_comparison_statistics.csv').exists(), 'Refusing to overwrite results'
    original_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    df = pd.read_csv(SOURCE)
    assert df.filename.is_unique and df.split.eq('val').all() and len(df) == 2020
    features = [c for c in df if c.startswith('era5_') and c != 'era5_match_status']
    assert len(features) == 27 and df[features].notna().all().all()
    pairwise = []
    for true in CLASSES:
        correct = df[(df.true_class == true) & (df.predicted_class == true)]
        for pred in CLASSES:
            if true == pred:
                continue
            errors = df[(df.true_class == true) & (df.predicted_class == pred)]
            confused_correct = df[(df.true_class == pred) & (df.predicted_class == pred)]
            for kind, reference in [('within_true_class', correct), ('within_predicted_class', confused_correct)]:
                for feature in features:
                    a, b = errors[feature], reference[feature]
                    u, p = mannwhitneyu(a, b, alternative='two-sided', method='asymptotic')
                    row = dict(comparison_type=kind, error_group=f'{true} -> {pred}', reference_group=f'{true if kind == "within_true_class" else pred} -> {true if kind == "within_true_class" else pred}', feature=feature, mann_whitney_u=u, p_value=p, rank_biserial_error_minus_reference=2*u/(len(a)*len(b))-1)
                    row.update({'error_'+k:v for k,v in stats(a).items()})
                    row.update({'reference_'+k:v for k,v in stats(b).items()})
                    pairwise.append(row)
    pairs = pd.DataFrame(pairwise)
    pairs['bh_q_value'] = bh(pairs.p_value)
    pairs.to_csv(BASE / 'pairwise_comparison_statistics.csv', index=False)
    omnibus = []
    descriptive = []
    for mode, fixed, varying in [('within_true_class', 'true_class', 'predicted_class'), ('within_predicted_class', 'predicted_class', 'true_class')]:
        for cls in CLASSES:
            sub = df[df[fixed] == cls]
            for feature in features:
                groups = [sub[sub[varying] == c][feature] for c in CLASSES]
                h, p = kruskal(*groups)
                omnibus.append(dict(comparison_type=mode, fixed_class=cls, feature=feature, N=len(sub), kruskal_statistic=h, p_value=p, epsilon_squared=max(0, (h-2)/(len(sub)-3))))
                for c, values in zip(CLASSES, groups):
                    descriptive.append(dict(comparison_type=mode, fixed_class=cls, variable_class=c, feature=feature, **stats(values)))
    tests = pd.DataFrame(omnibus)
    for mode in tests.comparison_type.unique():
        mask = tests.comparison_type == mode
        tests.loc[mask, 'bh_q_value'] = bh(tests.loc[mask, 'p_value'])
    tests.to_csv(BASE / 'omnibus_tests.csv', index=False)
    pd.DataFrame(descriptive).merge(tests, on=['comparison_type', 'fixed_class', 'feature'], suffixes=('', '_total'), validate='many_to_one').to_csv(BASE / 'group_statistics_and_tests.csv', index=False)
    figure_dir = BASE / 'boxplots'
    figure_dir.mkdir(exist_ok=False)
    for feature in features:
        low, high = df[feature].min(), df[feature].max()
        span = high-low if high > low else 1
        def y(value):
            return 320 - (value-low)/span*250
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="410">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="20" y="24" font-size="16">{feature}</text>']
        for i, true in enumerate(CLASSES):
            svg.append(f'<text x="{i*340+90}" y="50">True {true}</text>')
            for j, predicted in enumerate(CLASSES):
                values = df[(df.true_class == true) & (df.predicted_class == predicted)][feature]
                q1, med, q3 = values.quantile([.25, .5, .75])
                lower = values[values >= q1-1.5*(q3-q1)].min()
                upper = values[values <= q3+1.5*(q3-q1)].max()
                x = i*340+j*105+55
                svg += [f'<line x1="{x}" x2="{x}" y1="{y(lower)}" y2="{y(upper)}" stroke="black"/>', f'<rect x="{x-25}" y="{y(q3)}" width="50" height="{max(.5,y(q1)-y(q3))}" fill="lightblue" stroke="black"/>', f'<line x1="{x-25}" x2="{x+25}" y1="{y(med)}" y2="{y(med)}" stroke="red"/>', f'<text x="{x-35}" y="350" font-size="12">{predicted}</text>', f'<text x="{x-25}" y="370" font-size="12">n={len(values)}</text>']
        svg += [f'<text x="20" y="398" font-size="12">Shared vertical range {low:.4f} to {high:.4f} from bottom to top   Red line median   Box IQR   Whiskers 1.5 IQR</text>', '</svg>']
        (figure_dir / (feature+'.svg')).write_text('\n'.join(svg), encoding='utf-8')
    lines = ['# Model C validation ERA5 group tests', '', 'Model C full image 384 only. All 2020 validation images provide reference groups; the six error groups contain 552 images. All 27 requested features are complete. No training, inference, test access or changes to prior outputs.', '', '## Methods', '', 'Within true class comparisons contrast each error direction with correct predictions of that true class. Within predicted class comparisons contrast each error direction with correct predictions of the confused class. These answer different questions: error characteristics and possible residual class distinction respectively.', '', 'Mann Whitney tests are two sided asymptotic with tie correction. Rank biserial effect is 2U divided by the product of sample counts minus 1, with errors first. Positive means larger values among errors. BH adjustment covers all 324 pairwise tests together. Kruskal Wallis tests compare all three prediction outcomes within each true class and all three true classes within each prediction. Each omnibus family has 81 tests with separate BH adjustment. Epsilon squared is max zero or H minus k plus 1 divided by N minus k.', '', 'Standard deviations use ddof 1 and quartiles use linear interpolation. Boxplots omit outlier points only for display; all observations enter tests. Related weather summaries are correlated. Tests do not adjust for farmer clustering, site or season. Validation has been explored repeatedly. Statistical differences do not prove correction ability or causal effects.', '', '## Strongest pairwise differences', '']
    for kind in ['within_true_class', 'within_predicted_class']:
        lines += ['### '+kind, '', '| Error | Reference | Feature | Error median | Reference median | Effect | BH q |', '|---|---|---|---:|---:|---:|---:|']
        top = pairs[(pairs.comparison_type == kind) & (pairs.bh_q_value < .05)].copy()
        top['absolute_effect'] = top.rank_biserial_error_minus_reference.abs()
        for r in top.sort_values('absolute_effect', ascending=False).head(15).itertuples():
            lines.append(f'| {r.error_group} | {r.reference_group} | {r.feature} | {r.error_median:.4f} | {r.reference_median:.4f} | {r.rank_biserial_error_minus_reference:.4f} | {r.bh_q_value:.4g} |')
        lines += ['', f'Significant comparisons after BH: {len(top)} of 162. The complete table retains all results including nonsignificant results.', '']
    lines += ['## Files', '', '- pairwise_comparison_statistics.csv', '- omnibus_tests.csv', '- group_statistics_and_tests.csv', '- boxplots contains 27 feature figures', '', 'The pairwise and omnibus families contain more comparisons than the earlier M1 five feature analysis, so adjusted p values are not directly comparable to its smaller family.']
    (BASE / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == original_hash
    (BASE / 'audit.json').write_text(json.dumps(dict(source=str(SOURCE), sha256=original_hash, validation_rows=len(df), error_rows=int((df.true_class != df.predicted_class).sum()), features=features), indent=2), encoding='utf-8')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
