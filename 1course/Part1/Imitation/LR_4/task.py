import numpy as np
import pandas as pd
import math
import time
from scipy import stats
import simpy
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# ============================================================
# Параметры варианта 8
# ============================================================
TRAIN_SEED = 9070
VAL_SEEDS = list(range(9800, 9850))   # 50
TEST_SEEDS = list(range(3700, 3730))  # 30

HORIZON = 1440
DEG_RATE = 0.008
FAIL_RATE = 0.010
REPAIR_MEAN = 10.0
PLANNED_DUR = 5.0
COOLDOWN = 40.0
HITS_NEEDED = 4

THETAS = [1.5, 1.9, 2.3, 2.7]

COST_DOWNTIME = 100.0
COST_PLANNED = 50.0
COST_EMERGENCY = 200.0
COST_FALSE_ALARM = 10.0

DEGRADATION_SHIFT = 1.8

# ============================================================
# Вспомогательные функции
# ============================================================
def ci95(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return (np.nan, np.nan)
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return (m - h, m + h)

# ============================================================
# Детектор
# ============================================================
def train_detector(seed=TRAIN_SEED, n_samples=10000):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, 4))
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    mad = np.where(mad == 0, 1e-6, mad)
    scale = 1.4826 * mad
    return med, scale

def detector_score(x, med, scale):
    z = np.abs(x - med) / scale
    return float(np.max(z))

# ============================================================
# Один прогон
# ============================================================
def run_once(seed, policy, theta=None, med=None, scale=None, trace=False):
    ss = np.random.SeedSequence(seed)
    rng_deg, rng_fail, rng_rep, rng_telem = [
        np.random.default_rng(child) for child in ss.spawn(4)
    ]

    p_deg = 1.0 - math.exp(-DEG_RATE)
    p_fail = 1.0 - math.exp(-FAIL_RATE)

    state = 'normal'
    remaining_down = 0.0
    cooldown_until = -1.0
    hits = 0
    deg_start = None

    downtime = 0.0
    degradations = 0
    failures = 0
    planned_maint = 0
    false_alarms = 0
    missed_failures = 0
    detection_delays = []
    censored_episodes = 0
    events_trace = []

    env = simpy.Environment()

    def hourly_process():
        nonlocal state, remaining_down, cooldown_until, hits, deg_start
        nonlocal downtime, degradations, failures, planned_maint
        nonlocal false_alarms, missed_failures, censored_episodes

        for t in range(1, HORIZON + 1):
            u_deg = rng_deg.random()
            u_fail = rng_fail.random()
            rep_dur_t = rng_rep.exponential(REPAIR_MEAN)
            noise = rng_telem.normal(0.0, 1.0, size=4)

            if remaining_down > 0:
                used = min(1.0, remaining_down)
                downtime += used
                remaining_down -= used
                if remaining_down <= 0:
                    state = 'normal'
                    cooldown_until = t + COOLDOWN
                    hits = 0
                if trace:
                    events_trace.append((t, state, np.nan, 'downtime'))
                continue

            if policy == 'predictive' and state in ('normal', 'degraded') and t >= cooldown_until:
                x = noise.copy()
                if state == 'degraded':
                    x = x + DEGRADATION_SHIFT
                score = detector_score(x, med, scale)
                if score > theta:
                    hits += 1
                else:
                    hits = 0

                if hits >= HITS_NEEDED:
                    if state == 'normal':
                        false_alarms += 1
                    else:
                        if deg_start is not None:
                            detection_delays.append(t - deg_start)
                    planned_maint += 1
                    state = 'maintenance'
                    remaining_down = PLANNED_DUR
                    used = min(1.0, remaining_down)
                    downtime += used
                    remaining_down -= used
                    if remaining_down <= 0:
                        state = 'normal'
                        cooldown_until = t + COOLDOWN
                    hits = 0
                    if trace:
                        events_trace.append((t, 'maintenance', score, 'planned'))
                    continue
                if trace:
                    events_trace.append((t, state, score, 'sense'))

            if state == 'normal' and t >= cooldown_until:
                if u_deg < p_deg:
                    state = 'degraded'
                    degradations += 1
                    deg_start = t
                    hits = 0
                    if trace:
                        events_trace.append((t, 'degraded', np.nan, 'degrade'))

            elif state == 'degraded':
                if u_fail < p_fail:
                    state = 'failed'
                    failures += 1
                    missed_failures += 1
                    remaining_down = rep_dur_t
                    used = min(1.0, remaining_down)
                    downtime += used
                    remaining_down -= used
                    if remaining_down <= 0:
                        state = 'normal'
                        cooldown_until = t + COOLDOWN
                    if trace:
                        events_trace.append((t, 'failed', np.nan, 'failure'))
                    continue

            if trace and policy != 'predictive' and state not in ('maintenance', 'failed'):
                events_trace.append((t, state, np.nan, 'step'))

            if policy == 'predictive' and state == 'degraded' and t == HORIZON:
                censored_episodes += 1

            yield env.timeout(1)

    env.process(hourly_process())
    env.run(until=HORIZON)

    cost = (COST_DOWNTIME * downtime
            + COST_PLANNED * planned_maint
            + COST_EMERGENCY * failures
            + COST_FALSE_ALARM * false_alarms)

    res = {
        'seed': seed,
        'policy': policy,
        'theta': theta,
        'downtime': downtime,
        'availability': 1.0 - downtime / HORIZON,
        'degradations': degradations,
        'failures': failures,
        'planned_maint': planned_maint,
        'false_alarms': false_alarms,
        'missed_failures': missed_failures,
        'detection_delay_mean': float(np.mean(detection_delays)) if detection_delays else np.nan,
        'detection_delay_count': len(detection_delays),
        'censored_episodes': censored_episodes,
        'cost': cost,
    }
    if trace:
        return res, events_trace
    return res

# ============================================================
# Графики
# ============================================================
def plot_tradeoff():
    trade = pd.read_csv('lab4_validation_tradeoff.csv')
    agg = trade.groupby('theta').agg({
        'false_alarms_pred': 'mean',
        'downtime_diff': 'mean',
        'cost_diff': 'mean'
    }).reset_index()

    plt.figure()
    plt.plot(agg['false_alarms_pred'], agg['downtime_diff'], marker='o', linewidth=2)
    for _, r in agg.iterrows():
        plt.annotate(f"θ={r['theta']}",
                     (r['false_alarms_pred'], r['downtime_diff']),
                     textcoords='offset points', xytext=(5, 5))
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel('Среднее число ложных тревог (предиктивная политика)')
    plt.ylabel('Парная разность простоя\n(Reactive − Predictive), ч')
    plt.title('Компромисс: ложные тревоги vs выигрыш в простое')
    plt.tight_layout()
    plt.savefig('lab4_plot_tradeoff.png', dpi=300)
    plt.close()

def plot_trace(best_theta=2.3):
    tr = pd.read_csv('lab4_trace.csv')
    pred_tr = tr[tr['score'].notna()].copy()
    if pred_tr.empty:
        print("Нет score в трассе — пропускаем plot_trace.")
        return

    plt.figure(figsize=(12, 5))
    plt.plot(pred_tr['hour'], pred_tr['score'], linewidth=1.2, label='score')
    plt.axhline(best_theta, color='red', linestyle='--', label=f'θ*={best_theta}')
    states = tr['state'].values
    hours = tr['hour'].values
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            plt.axvline(hours[i], color='black', alpha=0.2, linestyle=':')
    plt.xlabel('Час')
    plt.ylabel('Score детектора')
    plt.title('Временная трасса одного прогона (seed=3700)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('lab4_plot_trace.png', dpi=300)
    plt.close()

def plot_sensitivity():
    test = pd.read_csv('lab4_test.csv')
    react = test[test['policy'] == 'reactive'].set_index('seed')
    pred = test[test['policy'] == 'predictive'].set_index('seed')
    common = react.index.intersection(pred.index)

    prices = [50, 100, 150, 200, 300, 500, 1000]
    means, los, his = [], [], []

    for p in prices:
        c_react = (p * react.loc[common, 'downtime']
                   + COST_PLANNED * react.loc[common, 'planned_maint']
                   + COST_EMERGENCY * react.loc[common, 'failures']
                   + COST_FALSE_ALARM * react.loc[common, 'false_alarms'])
        c_pred = (p * pred.loc[common, 'downtime']
                  + COST_PLANNED * pred.loc[common, 'planned_maint']
                  + COST_EMERGENCY * pred.loc[common, 'failures']
                  + COST_FALSE_ALARM * pred.loc[common, 'false_alarms'])
        d = (c_react - c_pred).values
        m = np.mean(d)
        lo, hi = ci95(d)
        means.append(m); los.append(lo); his.append(hi)

    plt.figure()
    plt.plot(prices, means, marker='o', linewidth=2)
    plt.fill_between(prices, los, his, alpha=0.2)
    plt.axhline(0, color='gray', linestyle='--')
    plt.xlabel('Цена часа простоя, у.е.')
    plt.ylabel('Парная разность стоимости\n(Reactive − Predictive)')
    plt.title('Чувствительность к цене часа простоя')
    plt.tight_layout()
    plt.savefig('lab4_plot_sensitivity.png', dpi=300)
    plt.close()

# ============================================================
# main
# ============================================================
def main():
    t0 = time.time()
    med, scale = train_detector()
    print("Детектор обучен. med =", med, "scale =", scale)

    # ---------- Проверочная выборка ----------
    print("\nПроверочная выборка: reactive + predictive по всем θ...")
    val_react_rows = []
    val_pred_rows = []

    for seed in VAL_SEEDS:
        r_react = run_once(seed, 'reactive', theta=None, med=med, scale=scale)
        r_react['split'] = 'validation'
        val_react_rows.append(r_react)

    for theta in THETAS:
        costs = []
        for seed in VAL_SEEDS:
            r = run_once(seed, 'predictive', theta=theta, med=med, scale=scale)
            r['split'] = 'validation'
            val_pred_rows.append(r)
            costs.append(r['cost'])
        m = np.mean(costs)
        lo, hi = ci95(costs)
        print(f"  θ={theta}: средняя стоимость = {m:.2f} [{lo:.2f}, {hi:.2f}]")

    val_react_df = pd.DataFrame(val_react_rows)
    val_pred_df_full = pd.DataFrame(val_pred_rows)

    val_df = pd.concat([val_pred_df_full, val_react_df], ignore_index=True)
    val_df.to_csv('lab4_validation.csv', index=False)

    print(f"\nDEBUG: val_pred_df_full shape = {val_pred_df_full.shape}")
    print(f"DEBUG: theta unique = {val_pred_df_full['theta'].unique()}")

    mean_by_theta = val_pred_df_full.groupby('theta')['cost'].mean()
    print(f"DEBUG: mean_by_theta:\n{mean_by_theta}")

    min_cost = mean_by_theta.min()
    ties = mean_by_theta[np.isclose(mean_by_theta, min_cost, atol=1e-9)].index.tolist()
    print(f"DEBUG: min_cost = {min_cost}, ties = {ties}")

    if not ties:
        best_theta = float(mean_by_theta.idxmin())
        print(f"WARNING: ties empty, fallback на idxmin = {best_theta}")
    else:
        best_theta = float(min(ties))
    print(f"\nВыбранный порог θ* = {best_theta}")

    # ---------- Данные для графика компромисса (переиспользуем) ----------
    pred_idx = {(r['theta'], r['seed']): r for r in val_pred_rows}
    react_idx = {r['seed']: r for r in val_react_rows}
    trade_rows = []
    for theta in THETAS:
        for seed in VAL_SEEDS:
            r_pred = pred_idx[(theta, seed)]
            r_react = react_idx[seed]
            trade_rows.append({
                'theta': theta,
                'seed': seed,
                'false_alarms_pred': r_pred['false_alarms'],
                'downtime_diff': r_react['downtime'] - r_pred['downtime'],
                'cost_diff': r_react['cost'] - r_pred['cost'],
            })
    pd.DataFrame(trade_rows).to_csv('lab4_validation_tradeoff.csv', index=False)

    # ---------- Тестовая выборка ----------
    print("\nТестовая выборка: сравнение политик...")
    test_rows = []
    trace_rows = None

    for seed in TEST_SEEDS:
        r_react = run_once(seed, 'reactive', theta=None, med=med, scale=scale)
        r_react['split'] = 'test'
        test_rows.append(r_react)

        r_pred, trace = run_once(seed, 'predictive', theta=best_theta, med=med, scale=scale, trace=True)
        r_pred['split'] = 'test'
        test_rows.append(r_pred)

        if seed == TEST_SEEDS[0]:
            trace_rows = trace

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv('lab4_test.csv', index=False)

    # ---------- Парные разности ----------
    react = test_df[test_df['policy'] == 'reactive'].set_index('seed')
    pred = test_df[test_df['policy'] == 'predictive'].set_index('seed')
    common = react.index.intersection(pred.index)

    diff_rows = []
    for metric in ['downtime', 'cost', 'availability', 'false_alarms', 'failures', 'planned_maint']:
        d = (react.loc[common, metric] - pred.loc[common, metric]).dropna().values
        if len(d) >= 2:
            lo, hi = ci95(d)
            diff_rows.append({
                'metric': metric,
                'mean_diff': float(np.mean(d)),
                'ci_lo': float(lo),
                'ci_hi': float(hi),
                'n': len(d),
                'significant': bool(lo > 0 or hi < 0)
            })
    pd.DataFrame(diff_rows).to_csv('lab4_paired_diffs.csv', index=False)

    print("\nПарные разности D = Reactive − Predictive:")
    for r in diff_rows:
        sig = 'значимо' if r['significant'] else 'незначимо'
        print(f"  {r['metric']:15s}: {r['mean_diff']:+.2f} "
              f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] ({sig})")

    # ---------- Трасса ----------
    if trace_rows:
        pd.DataFrame(trace_rows, columns=['hour', 'state', 'score', 'event']).to_csv(
            'lab4_trace.csv', index=False
        )

    # ---------- Сводка ----------
    print("\nСводка по тестовой выборке:")
    for pol in ['reactive', 'predictive']:
        sub = test_df[test_df['policy'] == pol]
        print(f"\n{pol}:")
        for m in ['downtime', 'availability', 'failures', 'planned_maint',
                  'false_alarms', 'missed_failures', 'cost']:
            vals = sub[m].dropna().values
            mu_ = np.mean(vals)
            lo, hi = ci95(vals)
            print(f"  {m:18s}: {mu_:8.2f} [{lo:8.2f}, {hi:8.2f}]")

    # ---------- Графики ----------
    print("\nПостроение графиков...")
    plot_tradeoff()
    plot_trace(best_theta=best_theta)
    plot_sensitivity()
    print("Готово: lab4_plot_tradeoff.png, lab4_plot_trace.png, lab4_plot_sensitivity.png")

    print(f"\nОбщее время: {time.time() - t0:.1f} сек.")

if __name__ == '__main__':
    main()