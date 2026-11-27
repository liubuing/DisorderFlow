"""Retrospective permutation diagnostics and conditional screening power planning."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import hypergeom, norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/target_conditioned_abeta_pairs_v2/evaluation.json'
PLAN = ROOT/'docs/CR9114_H3_PANEL_PREREG_V1.md'
OUT = ROOT/'results/screening_statistics_v1'
SEED = 20261118


def top_weights(values, slots):
    values = np.asarray(values)
    cutoff = np.sort(values)[-slots]
    weights = (values > cutoff).astype(float)
    ties = values == cutoff
    weights[ties] = (slots-weights.sum())/ties.sum()
    return weights


def ideal_power(population, alpha, desired_recalls):
    """Fixed budget, fixed true-top size; Fisher noncentral overlap alternatives.

    Each alternative is calibrated to its EXPECTED recall. This conditional
    model supplies a power curve, not the power of a particular trained model.
    """
    slots = math.ceil(population*.2)
    overlaps = np.arange(slots+1)
    null = hypergeom(population, slots, slots)
    reject = null.sf(overlaps-1) <= alpha
    critical = int(overlaps[reject][0]) if reject.any() else None
    valid = (population-slots) >= (slots-overlaps)
    support = overlaps[valid]

    def logchoose(n, k):
        return gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)

    base = logchoose(slots, support)+logchoose(population-slots, slots-support)

    def distribution(log_odds):
        logits = base+support*log_odds
        return np.exp(logits-logsumexp(logits))

    def power_at(recall):
        log_odds = brentq(lambda odds: distribution(odds)@support/slots-recall, -30, 30)
        probabilities = distribution(log_odds)
        power = float(probabilities[support >= critical].sum()) if critical is not None else 0.0
        return {'expected_recall': recall, 'selection_odds_ratio': math.exp(log_odds), 'power': power}

    minimum = None
    if critical is not None and power_at(.99)['power'] >= .8:
        minimum = brentq(lambda r: power_at(r)['power']-.8, slots/population, .99)
    return {'independent_units_assumed': population, 'budget': slots, 'true_top_count': slots,
            'alpha': alpha, 'random_expected_recall': slots/population,
            'critical_overlap': critical, 'critical_observed_recall': critical/slots if critical else None,
            'actual_null_size': float(null.sf(critical-1)) if critical else 0.0,
            'expected_recall_for_80percent_power': minimum,
            'alternatives': [power_at(r) for r in desired_recalls if r > slots/population]}


def permutation_metrics(endpoint, predictions, studies, rng, draws=100000):
    """Uniform pair permutations and exact within-study permutations.

    The within-study null assumes exchangeability within each study. Shared
    clone/ligand dependencies and assay uncertainty remain outside this model.
    """
    endpoint, predictions = np.asarray(endpoint), np.asarray(predictions)
    n, slots = len(endpoint), math.ceil(.2*len(endpoint))
    y = rankdata(endpoint)
    y -= y.mean()
    pred_rank = rankdata(predictions)
    pred_rank -= pred_rank.mean()
    norm_product = np.linalg.norm(y)*np.linalg.norm(pred_rank)
    selection = top_weights(predictions, slots)
    truth = top_weights(endpoint, slots)
    rho = float(y@pred_rank/norm_product) if norm_product else 0.0
    recall = float(selection@truth/slots)

    def counts(permutations):
        array = np.array(permutations)
        rhos = y[array]@pred_rank/norm_product if norm_product else np.zeros(len(array))
        recalls = truth[array]@selection/slots
        return int((rhos >= rho-1e-12).sum()), int((recalls >= recall-1e-12).sum()), len(array)

    if n <= 8:
        global_counts = counts(list(itertools.permutations(range(n))))
        exact = True
    else:
        # Independent uniform permutations; +1 correction below for Monte Carlo.
        permutations = np.argsort(rng.random((draws, n)), axis=1)
        global_counts = counts(permutations)
        exact = False
    blocks = [[i for i, study in enumerate(studies) if study == name] for name in sorted(set(studies))]
    block_count = math.prod(math.factorial(len(block)) for block in blocks)
    if block_count > 100000:
        raise ValueError('Within-study exact enumeration exceeds the fixed execution budget')
    permutations = []
    for choices in itertools.product(*[list(itertools.permutations(block)) for block in blocks]):
        order = np.arange(n)
        for positions, values in zip(blocks, choices):
            order[positions] = values
        permutations.append(order)
    conditional_counts = counts(permutations)

    def report(values, is_exact):
        numerator_rho, numerator_recall, denominator = values
        correction = int(not is_exact)
        return {'draws': denominator, 'exact': is_exact,
                'spearman_one_sided_p': (numerator_rho+correction)/(denominator+correction),
                'top20_one_sided_p': (numerator_recall+correction)/(denominator+correction)}

    return {'spearman': rho, 'top20_recall': recall, 'budget': slots,
            'global_uniform_pair_null': report(global_counts, exact),
            'within_study_exchangeability_null': report(conditional_counts, True),
            'study_block_sizes': [len(block) for block in blocks]}


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(order))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order)-rank)*pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def main():
    source = json.loads(SOURCE.read_text())
    plan = PLAN.read_bytes()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        'classification': 'posthoc_diagnostics_and_conditional_design_power',
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'plan_sha256': hashlib.sha256(plan).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'seed': SEED, 'global_mc_draws': 100000, 'alpha': .05,
        'multiplicity': 'Holm adjustment across 6 arm/pool comparisons for each endpoint/null separately',
        'CR9114_counts': 'n437 k88; parent/mutant207 with 85 true-top records, per existing draft. Raw source table not independently located in this run.',
        'power_model': 'fixed-budget Fisher noncentral hypergeometric overlap with odds calibrated to expected recall',
        'dependence': 'Hypothetical effective independent unit counts 437,220,110,55; illustrative sensitivity, not estimated clusters.',
        'measurement_noise': 'Independent equal Gaussian log10 errors assumed only for sensitivity. Actual assay uncertainty and cross-study bias unknown.',
    }
    protocol_file = OUT/'protocol.json'
    if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
        raise ValueError('Protocol changed; use a new experiment version')
    protocol_file.write_text(json.dumps(protocol, indent=2)+'\n')
    rng = np.random.default_rng(SEED)
    diagnostics = {}
    keys = []
    pairs = {row['pair_id']: row for row in source['pairs']}
    for name, pool in source['pools'].items():
        ids = next(iter(pool['arms'].values()))['predicted_order_strongest_first']
        # Predictions were saved in panel order, not their ranked order.
        selected = set(ids)
        rows = [row for row in source['pairs'] if row['pair_id'] in selected]
        endpoint = [row['endpoint'] for row in rows]
        studies = [row['study_doi'] for row in rows]
        diagnostics[name] = {}
        for arm, record in pool['arms'].items():
            if len(record['predictions']) != len(rows):
                raise ValueError('Prediction alignment mismatch')
            result = permutation_metrics(endpoint, record['predictions'], studies, rng)
            if abs(result['spearman']-record['metrics_on_point_estimates']['spearman']) > 1e-10:
                raise ValueError('Recomputed correlation differs from source')
            diagnostics[name][arm] = result
            keys.append((name, arm))
    for null in ('global_uniform_pair_null', 'within_study_exchangeability_null'):
        for endpoint in ('spearman_one_sided_p', 'top20_one_sided_p'):
            adjusted = holm([diagnostics[pool][arm][null][endpoint] for pool, arm in keys])
            for (pool, arm), value in zip(keys, adjusted):
                diagnostics[pool][arm][null][endpoint+'_holm6'] = value
    planning = [ideal_power(n, alpha, [.25,.30,.35,.40,.50]) for n in [437,220,110,55] for alpha in [.05,.05/3]]
    critical = next(r['critical_overlap'] for r in planning if r['independent_units_assumed'] == 437 and r['alpha'] == .05)
    parent_null = hypergeom(207, 85, 88)
    category_baseline = {'selection': 'uniformly sample 88 from the 207 parent/mutant records',
                         'expected_hits': 88*85/207,
                         'expected_recall': 85/207,
                         'probability_reject_global_random_null': float(parent_null.sf(critical-1)),
                         'counts_status': 'conditional on draft counts; source-level recheck pending'}
    delta = math.log10(1.3/1.1)
    uncertainty = {'observed_log10_ratio_1p3_over_1p1': delta,
                   'actual_measurement_uncertainty': 'unknown',
                   'assumed_log10_SD_sensitivity': [{'SD_each': sd, 'probability_order_flips': float(norm.cdf(-delta/(math.sqrt(2)*sd)))} for sd in [.02,.05,.1,.2]]}
    output = {'protocol': protocol, 'abeta': diagnostics, 'conditional_power': planning,
              'CR9114_category_baseline': category_baseline, 'measurement_noise_sensitivity': uncertainty}
    (OUT/'evaluation.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'power_n437_alpha05': planning[0], 'category_only': category_baseline,
                      'abeta': diagnostics, 'noise': uncertainty}, indent=2))


if __name__ == '__main__':
    main()
