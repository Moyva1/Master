"""
ЛР1, вариант 8.
Сравнение архитектур: центральный сервер, периферийные узлы с отдельными
очередями, периферийные узлы с общей очередью.

Параметры варианта 8 (раздел 10.5.1):
λ = 0.60, N = 4, μ_равн = 0.25, μ_доп = 0.32,
горизонт 9500, прогрев 1100 (измеряемый интервал 8400),
сеть 0.04, f1 = 0.12, f2 = 0.18, seed 1800–1829.
"""
import simpy
import numpy as np
import pandas as pd
import math
import random
import sys
from scipy import stats

# ============================================================
# Параметры
# ============================================================
LAMBDA = 0.60
N_NODES = 4
MU_EQUAL = 0.25          # μ одного периферийного узла, равная мощность
MU_EXTRA = 0.32          # μ одного периферийного узла, дополнительная мощность
MU_CENTRAL = N_NODES * MU_EQUAL   # 1.0 — суммарная мощность центра
HORIZON = 9500
WARMUP = 1100
NETWORK = 0.04
F1, F2 = 0.12, 0.18
SEEDS = list(range(1800, 1830))
INTERVAL = HORIZON - WARMUP

# ============================================================
# Вспомогательные функции
# ============================================================
def integral_state_log(state_log, t_start, t_end):
    """Интегралы in_system и in_queue по [t_start, t_end].
    state_log = [(t, qlen, in_system)] — состояние ПОСЛЕ изменения."""
    L_int = Lq_int = 0.0
    for i in range(len(state_log) - 1):
        t_i, q_i, s_i = state_log[i]
        t_next = state_log[i + 1][0]
        lo, hi = max(t_i, t_start), min(t_next, t_end)
        if hi > lo:
            L_int += s_i * (hi - lo)
            Lq_int += q_i * (hi - lo)
    t_last, q_last, s_last = state_log[-1]
    if t_end > t_last:
        lo = max(t_last, t_start)
        if t_end > lo:
            L_int += s_last * (t_end - lo)
            Lq_int += q_last * (t_end - lo)
    return L_int, Lq_int

def integral_bool_log(log, t_start, t_end):
    """Время, когда состояние True, на [t_start, t_end]."""
    total = 0.0
    for i in range(len(log) - 1):
        t_i, s_i = log[i]
        t_next = log[i + 1][0]
        lo, hi = max(t_i, t_start), min(t_next, t_end)
        if hi > lo and s_i:
            total += hi - lo
    t_last, s_last = log[-1]
    if s_last and t_end > t_last:
        lo = max(t_last, t_start)
        if t_end > lo:
            total += t_end - lo
    return total

def ci95(values):
    n = len(values)
    if n < 2:
        return (np.nan, np.nan)
    m = float(np.mean(values))
    s = float(np.std(values, ddof=1))
    h = stats.t.ppf(0.975, n - 1) * s / math.sqrt(n)
    return (m - h, m + h)

def erlang_c(N, lam, mu):
    a = lam / mu
    if a >= N:
        return None
    num = a**N / math.factorial(N) * N / (N - a)
    den = sum(a**k / math.factorial(k) for k in range(N)) + num
    return num / den

# ============================================================
# Центральный сервер (M/M/1)
# ============================================================
class CentralServer:
    def __init__(self, env, mu, f, service_rng, failure_rng):
        self.env = env
        self.mu = mu
        self.srv_rng = service_rng
        self.fail_rng = failure_rng
        self.f = f
        self.up = True
        self.queue = simpy.PriorityStore(env)   # FIFO по времени прихода
        self.arrivals = 0
        self.lost = 0
        self.arrival_times = []
        self.lost_times = []
        self.completed = []                     # (arrival, completion)
        self.in_queue = 0
        self.in_service = 0
        self.state_log = [(0.0, 0, 0)]          # (t, qlen, in_system)
        self.busy_time = 0.0
        self.counter = 0
        self._wait = None
        self.all_down = False
        self.all_down_log = [(0.0, False)]      # для центра = «сервер недоступен»
        env.process(self._process())
        if f > 0:
            env.process(self._failure())

    def _log(self):
        self.state_log.append((self.env.now, self.in_queue, self.in_queue + self.in_service))

    def _notify(self):
        if self._wait is not None and not self._wait.triggered:
            self._wait.succeed()

    def _set_down(self, d):
        if d != self.all_down:
            self.all_down = d
            self.all_down_log.append((self.env.now, d))
        self._notify()

    def _failure(self):
        down_mean = self.f / (1 - self.f)
        while True:
            yield self.env.timeout(self.fail_rng.expovariate(1.0))
            self.up = False
            self._set_down(True)
            yield self.env.timeout(self.fail_rng.expovariate(1.0 / down_mean))
            self.up = True
            self._set_down(False)

    def _process(self):
        while True:
            if self.up and len(self.queue.items) > 0:
                item = yield self.queue.get()
                if not self.up:                    # упал, пока ждали
                    self.queue.put(item)
                    self._wait = self.env.event()
                    yield self._wait
                    continue
                arr = item.priority[0]
                self.in_queue -= 1
                self.in_service = 1
                self._log()
                start = self.env.now
                yield self.env.timeout(self.srv_rng.expovariate(self.mu))
                end = self.env.now
                lo, hi = max(start, WARMUP), min(end, HORIZON)
                if hi > lo:
                    self.busy_time += hi - lo
                self.in_service = 0
                self._log()
                self.completed.append((arr, self.env.now))
                yield self.env.timeout(NETWORK)    # сеть после освобождения сервера
            else:
                self._wait = self.env.event()
                yield self._wait

    def handle_arrival(self):
        self.arrivals += 1
        self.arrival_times.append(self.env.now)
        if not self.up:
            self.lost += 1
            self.lost_times.append(self.env.now)
            return
        self.in_queue += 1
        self._log()
        self.counter += 1
        self.queue.put(simpy.PriorityItem((self.env.now, self.counter), None))
        self._notify()

# ============================================================
# Периферийный узел (один M/M/1)
# ============================================================
class PeriphServer:
    def __init__(self, env, mu, f, service_rng, failure_rng, owner):
        self.env = env
        self.mu = mu
        self.srv_rng = service_rng
        self.fail_rng = failure_rng
        self.owner = owner
        self.f = f
        self.up = True
        self.queue = simpy.PriorityStore(env)
        self.completed = []
        self.in_queue = 0
        self.in_service = 0
        self.state_log = [(0.0, 0, 0)]
        self.busy_time = 0.0
        self.counter = 0
        self._wait = None
        env.process(self._process())
        if f > 0:
            env.process(self._failure())

    def _log(self):
        self.state_log.append((self.env.now, self.in_queue, self.in_queue + self.in_service))

    def _notify(self):
        if self._wait is not None and not self._wait.triggered:
            self._wait.succeed()

    def _failure(self):
        down_mean = self.f / (1 - self.f)
        while True:
            yield self.env.timeout(self.fail_rng.expovariate(1.0))
            self.up = False
            self.owner._update_all_down()
            yield self.env.timeout(self.fail_rng.expovariate(1.0 / down_mean))
            self.up = True
            self.owner._update_all_down()

    def _process(self):
        while True:
            if self.up and len(self.queue.items) > 0:
                item = yield self.queue.get()
                if not self.up:
                    self.queue.put(item)
                    self._wait = self.env.event()
                    yield self._wait
                    continue
                arr = item.priority[0]
                self.in_queue -= 1
                self.in_service = 1
                self._log()
                start = self.env.now
                yield self.env.timeout(self.srv_rng.expovariate(self.mu))
                end = self.env.now
                lo, hi = max(start, WARMUP), min(end, HORIZON)
                if hi > lo:
                    self.busy_time += hi - lo
                self.in_service = 0
                self._log()
                self.completed.append((arr, self.env.now))
                yield self.env.timeout(NETWORK)
            else:
                self._wait = self.env.event()
                yield self._wait

    def accept(self):
        self.in_queue += 1
        self._log()
        self.counter += 1
        self.queue.put(simpy.PriorityItem((self.env.now, self.counter), None))
        self._notify()

class SeparateQueues:
    """N независимых M/M/1, случайная маршрутизация с обходом по кругу."""
    def __init__(self, env, N, mu, f, service_rng, failure_rng, routing_rng):
        self.env = env
        self.N = N
        self.servers = [PeriphServer(env, mu, f, service_rng, failure_rng, self)
                        for _ in range(N)]
        self.route_rng = routing_rng
        self.arrivals = 0
        self.lost = 0
        self.arrival_times = []
        self.lost_times = []
        self.all_down = False
        self.all_down_log = [(0.0, False)]

    def _update_all_down(self):
        now_all = all(not s.up for s in self.servers)
        if now_all != self.all_down:
            self.all_down = now_all
            self.all_down_log.append((self.env.now, now_all))

    def handle_arrival(self):
        self.arrivals += 1
        self.arrival_times.append(self.env.now)
        start = self.route_rng.randint(0, self.N - 1)
        for k in range(self.N):
            idx = (start + k) % self.N
            if self.servers[idx].up:
                self.servers[idx].accept()
                return
        self.lost += 1
        self.lost_times.append(self.env.now)

# ============================================================
# Общая очередь (M/M/N)
# ============================================================
class CommonQueueServer:
    def __init__(self, env, mu, f, service_rng, failure_rng, owner):
        self.env = env
        self.mu = mu
        self.srv_rng = service_rng
        self.fail_rng = failure_rng
        self.owner = owner
        self.f = f
        self.up = True
        self.completed = []
        self.busy_time = 0.0
        self.wake = None
        if f > 0:
            env.process(self._failure())

    def _failure(self):
        down_mean = self.f / (1 - self.f)
        while True:
            yield self.env.timeout(self.fail_rng.expovariate(1.0))
            self.up = False
            self.owner._update_all_down()
            self.owner._notify_all()
            yield self.env.timeout(self.fail_rng.expovariate(1.0 / down_mean))
            self.up = True
            self.owner._update_all_down()
            self.owner._notify_all()

class CommonQueue:
    """N серверов и одна общая очередь; при недоступности всех — потеря."""
    def __init__(self, env, N, mu, f, service_rng, failure_rng):
        self.env = env
        self.N = N
        self.servers = [CommonQueueServer(env, mu, f, service_rng, failure_rng, self)
                        for _ in range(N)]
        self.queue = simpy.PriorityStore(env)
        self.arrivals = 0
        self.lost = 0
        self.arrival_times = []
        self.lost_times = []
        self.in_queue = 0
        self.in_service = 0
        self.state_log = [(0.0, 0, 0)]
        self.counter = 0
        self.all_down = False
        self.all_down_log = [(0.0, False)]
        for s in self.servers:
            env.process(self._process(s))

    def _log(self):
        self.state_log.append((self.env.now, self.in_queue, self.in_queue + self.in_service))

    def _update_all_down(self):
        now_all = all(not s.up for s in self.servers)
        if now_all != self.all_down:
            self.all_down = now_all
            self.all_down_log.append((self.env.now, now_all))

    def _notify_all(self):
        for s in self.servers:
            if s.wake is not None and not s.wake.triggered:
                s.wake.succeed()

    def _process(self, server):
        while True:
            if server.up and len(self.queue.items) > 0:
                item = yield self.queue.get()
                if not server.up:
                    self.queue.put(item)
                    server.wake = self.env.event()
                    yield server.wake
                    continue
                arr = item.priority[0]
                self.in_queue -= 1
                self.in_service += 1
                self._log()
                start = self.env.now
                yield self.env.timeout(server.srv_rng.expovariate(server.mu))
                end = self.env.now
                lo, hi = max(start, WARMUP), min(end, HORIZON)
                if hi > lo:
                    server.busy_time += hi - lo
                self.in_service -= 1
                self._log()
                server.completed.append((arr, self.env.now))
                yield self.env.timeout(NETWORK)
            else:
                server.wake = self.env.event()
                yield server.wake

    def handle_arrival(self):
        self.arrivals += 1
        self.arrival_times.append(self.env.now)
        if self.all_down:
            self.lost += 1
            self.lost_times.append(self.env.now)
            return
        self.in_queue += 1
        self._log()
        self.counter += 1
        self.queue.put(simpy.PriorityItem((self.env.now, self.counter), None))
        self._notify_all()

# ============================================================
# Один прогон
# ============================================================
def run_single(arch, mu_periph, f, seed):
    env = simpy.Environment()
    arrival_rng = random.Random(seed * 11 + 1)
    service_rng = random.Random(seed * 11 + 2)
    failure_rng = random.Random(seed * 11 + 3)
    routing_rng = random.Random(seed * 11 + 4)

    if arch == 'central':
        model = CentralServer(env, MU_CENTRAL, f, service_rng, failure_rng)
        N_servers = 1
    elif arch == 'separate':
        model = SeparateQueues(env, N_NODES, mu_periph, f, service_rng, failure_rng, routing_rng)
        N_servers = N_NODES
    elif arch == 'common':
        model = CommonQueue(env, N_NODES, mu_periph, f, service_rng, failure_rng)
        N_servers = N_NODES
    else:
        raise ValueError(arch)

    def arrivals():
        while True:
            yield env.timeout(arrival_rng.expovariate(LAMBDA))
            model.handle_arrival()

    env.process(arrivals())
    env.run(until=HORIZON)

    # Сбор метрик
    if arch == 'separate':
        all_completed = []
        busy_total = 0.0
        L_int = Lq_int = 0.0
        for s in model.servers:
            all_completed.extend(s.completed)
            busy_total += s.busy_time
            Li, Lqi = integral_state_log(s.state_log, WARMUP, HORIZON)
            L_int += Li; Lq_int += Lqi
        L = L_int / INTERVAL; Lq = Lq_int / INTERVAL
        arrival_times = model.arrival_times
        lost_times = model.lost_times
        all_down_log = model.all_down_log
    elif arch == 'common':
        all_completed = []
        busy_total = 0.0
        for s in model.servers:
            all_completed.extend(s.completed)
            busy_total += s.busy_time
        L_int, Lq_int = integral_state_log(model.state_log, WARMUP, HORIZON)
        L = L_int / INTERVAL; Lq = Lq_int / INTERVAL
        arrival_times = model.arrival_times
        lost_times = model.lost_times
        all_down_log = model.all_down_log
    else:  # central
        all_completed = model.completed
        busy_total = model.busy_time
        L_int, Lq_int = integral_state_log(model.state_log, WARMUP, HORIZON)
        L = L_int / INTERVAL; Lq = Lq_int / INTERVAL
        arrival_times = model.arrival_times
        lost_times = model.lost_times
        all_down_log = model.all_down_log

    W_vals = [c - a for (a, c) in all_completed if WARMUP <= c <= HORIZON]
    if not W_vals:
        W_vals = [np.nan]
    W = np.array(W_vals)

    arrivals_meas = sum(1 for t in arrival_times if WARMUP <= t <= HORIZON)
    lost_meas = sum(1 for t in lost_times if WARMUP <= t <= HORIZON)
    unavail = integral_bool_log(all_down_log, WARMUP, HORIZON)

    lost_rate = lost_meas / arrivals_meas if arrivals_meas > 0 else 0.0

    return {
        'arrivals': arrivals_meas,
        'lost': lost_meas,
        'lost_rate': lost_rate,
        'availability': 1.0 - lost_rate,
        'throughput': len(W_vals) / INTERVAL,
        'W_mean': float(np.mean(W)),
        'W_median': float(np.median(W)),
        'W_p95': float(np.percentile(W, 95)),
        'W_p99': float(np.percentile(W, 99)),
        'W_count': len(W_vals),
        'L': L,
        'Lq': Lq,
        'utilization': busy_total / (N_servers * INTERVAL),
        'unavailability': unavail / INTERVAL,
    }

def run_scenario(name, arch, mu_periph, f):
    rows = []
    for seed in SEEDS:
        m = run_single(arch, mu_periph, f, seed)
        m.update(scenario=name, arch=arch, seed=seed, f=f,
                 mu_periph=mu_periph if arch != 'central' else None)
        rows.append(m)
    return rows

# ============================================================
# main
# ============================================================
def main():
    scenarios = [
        ('C_base',       'central',  None,     0.0),
        ('P_sep_eq',     'separate', MU_EQUAL, 0.0),
        ('P_com_eq',     'common',   MU_EQUAL, 0.0),
        ('P_sep_extra',  'separate', MU_EXTRA, 0.0),
        ('P_com_extra',  'common',   MU_EXTRA, 0.0),
        ('C_f12',        'central',  None,     F1),
        ('C_f18',        'central',  None,     F2),
        ('P_sep_f12',    'separate', MU_EQUAL, F1),
        ('P_sep_f18',    'separate', MU_EQUAL, F2),
        ('P_com_f12',    'common',   MU_EQUAL, F1),
        ('P_com_f18',    'common',   MU_EQUAL, F2),
    ]

    # --- Аналитические ориентиры ---
    print("=" * 72)
    print("Аналитические ориентиры (вариант 8, f=0)")
    print("=" * 72)
    rho_c = LAMBDA / MU_CENTRAL
    W_c = 1 / (MU_CENTRAL - LAMBDA)
    print(f"Центр M/M/1: λ={LAMBDA}, μ={MU_CENTRAL}, ρ={rho_c:.4f}")
    print(f"  L={rho_c/(1-rho_c):.4f}, Lq={rho_c**2/(1-rho_c):.4f}, "
          f"W={W_c:.4f}, Wq={rho_c**2/(1-rho_c)/LAMBDA:.4f}")
    print(f"  С сетью: W={W_c + NETWORK:.4f}")

    lam_i = LAMBDA / N_NODES
    print(f"\nОтдельные очереди: N={N_NODES}, λ_i={lam_i:.4f}, μ_i={MU_EQUAL}, "
          f"ρ_i={lam_i/MU_EQUAL:.4f}")
    print(f"  W без сети = {1/(MU_EQUAL-lam_i):.4f}, с сетью = "
          f"{1/(MU_EQUAL-lam_i)+NETWORK:.4f}")

    for label, mu_p in [('равная мощность', MU_EQUAL), ('доп. мощность', MU_EXTRA)]:
        C = erlang_c(N_NODES, LAMBDA, mu_p)
        if C is not None:
            Wq = C / (N_NODES * mu_p - LAMBDA)
            W = Wq + 1 / mu_p
            print(f"\nОбщая очередь M/M/{N_NODES} ({label}, μ={mu_p}): "
                  f"Erlang C={C:.4f}")
            print(f"  Wq={Wq:.4f}, W без сети={W:.4f}, с сетью={W + NETWORK:.4f}")

    # --- Запуск ---
    print("\n" + "=" * 72)
    print("Запуск экспериментов (30 seed × 11 сценариев)")
    print("=" * 72)
    all_rows = []
    for name, arch, mu_p, f in scenarios:
        print(f"  {name:14s} arch={arch:9s} μ={mu_p} f={f}")
        all_rows.extend(run_scenario(name, arch, mu_p, f))

    df = pd.DataFrame(all_rows)
    df.to_csv('runs.csv', index=False)
    print(f"\nСохранено runs.csv: {len(df)} строк")

    # --- Сводка ---
    metrics = ['W_mean', 'W_median', 'W_p95', 'W_p99', 'L', 'Lq',
               'utilization', 'unavailability', 'lost_rate', 'availability', 'throughput']
    summary_rows = []
    for name, _, _, _ in scenarios:
        sub = df[df['scenario'] == name]
        row = {'scenario': name, 'n': len(sub)}
        for m in metrics:
            vals = sub[m].dropna().values
            row[f'{m}_mean'] = float(np.mean(vals)) if len(vals) else np.nan
            row[f'{m}_std']  = float(np.std(vals, ddof=1)) if len(vals) >= 2 else np.nan
            lo, hi = ci95(vals)
            row[f'{m}_ci_lo'] = lo
            row[f'{m}_ci_hi'] = hi
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv('summary.csv', index=False)
    print(f"Сохранено summary.csv: {len(summary_rows)} строк")

    print("\n" + "=" * 72)
    print("Сводка (среднее [95% ДИ])")
    print("=" * 72)
    for row in summary_rows:
        print(f"\n{row['scenario']} (n={row['n']})")
        for m in ['W_mean', 'W_p95', 'L', 'Lq', 'utilization', 'unavailability', 'lost_rate']:
            mu_ = row[f'{m}_mean']; lo = row[f'{m}_ci_lo']; hi = row[f'{m}_ci_hi']
            if pd.notna(mu_):
                print(f"  {m:15s}: {mu_:8.4f}  [{lo:8.4f}, {hi:8.4f}]")

    # --- Парные разности ---
    pairs = [
        ('P_sep_eq', 'C_base'), ('P_com_eq', 'C_base'), ('P_com_eq', 'P_sep_eq'),
        ('P_sep_extra', 'C_base'), ('P_com_extra', 'C_base'),
        ('C_f12', 'C_base'), ('C_f18', 'C_base'),
        ('P_sep_f12', 'P_sep_eq'), ('P_sep_f18', 'P_sep_eq'),
        ('P_com_f12', 'P_com_eq'), ('P_com_f18', 'P_com_eq'),
    ]
    diff_rows = []
    for a, b in pairs:
        da = df[df['scenario'] == a].set_index('seed').sort_index()
        db = df[df['scenario'] == b].set_index('seed').sort_index()
        common = da.index.intersection(db.index)
        for m in ['W_mean', 'W_p95', 'L', 'Lq', 'utilization', 'lost_rate']:
            diffs = (da.loc[common, m] - db.loc[common, m]).dropna().values
            if len(diffs) >= 2:
                lo, hi = ci95(diffs)
                diff_rows.append({
                    'A': a, 'B': b, 'metric': m,
                    'mean_diff': float(np.mean(diffs)),
                    'ci_lo': lo, 'ci_hi': hi, 'n': len(diffs),
                    'significant': 'да' if (lo > 0 or hi < 0) else 'нет',
                })
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv('paired_diffs.csv', index=False)
    print(f"\nСохранено paired_diffs.csv: {len(diff_df)} строк")
    print("\nЗначимые парные разности (A − B, 95% ДИ):")
    for _, r in diff_df[diff_df['significant'] == 'да'].iterrows():
        print(f"  {r['A']} − {r['B']} [{r['metric']:12s}]: "
              f"{r['mean_diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")

if __name__ == '__main__':
    if '--quick' in sys.argv:
        SEEDS[:] = SEEDS[:3]
        print("Быстрый режим: 3 seed вместо 30")
    main()