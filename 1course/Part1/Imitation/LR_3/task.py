import numpy as np
import pandas as pd
import math
from collections import deque
import time

# ==========================================
# Параметры варианта 8
# ==========================================
GRID_SIZE = 26
NUM_AGENTS = 26
NUM_ANOMALIES = 11
HORIZON = 380
ANOMALY_START_MAX = 320
ANOMALY_LIFE_MIN, ANOMALY_LIFE_MAX = 35, 70

SENSOR_RADIUS = 3
COMM_RADIUS = 4
MESSAGE_LOSS = 0.18
MOVE_PERIOD = 11
COMM_PERIOD = 7
FALSE_ALARM_PROB = 0.0005

SEEDS = range(2700, 2730) # 30 прогонов

def manhattan(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

class Anomaly:
    def __init__(self, id, pos, start_step, duration):
        self.id = id
        self.pos = pos
        self.start = start_step
        self.end = start_step + duration
        self.detected = False
        self.detection_step = None

    def is_active(self, step):
        return self.start <= step < self.end

class Agent:
    def __init__(self, id, pos, policy):
        self.id = id
        self.pos = pos
        self.policy = policy
        self.local_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int) - 1 # -1 = не видел
        self.target = None
        self.moves = 0
        self.sent_msgs = 0
        self.delivered_msgs = 0

    def sense(self, step, anomalies):
        """Обновляет локальную карту и проверяет аномалии/ложные тревоги"""
        detections = []
        false_alarms = 0
        
        # 1. Обновление карты и поиск активных аномалий в радиусе
        active_in_radius = False
        for x in range(max(0, self.pos[0]-SENSOR_RADIUS), min(GRID_SIZE, self.pos[0]+SENSOR_RADIUS+1)):
            for y in range(max(0, self.pos[1]-SENSOR_RADIUS), min(GRID_SIZE, self.pos[1]+SENSOR_RADIUS+1)):
                if manhattan(self.pos, (x, y)) <= SENSOR_RADIUS:
                    self.local_map[x, y] = step
                    
        for a in anomalies:
            if a.is_active(step) and manhattan(self.pos, a.pos) <= SENSOR_RADIUS:
                detections.append(a)
                active_in_radius = True
                
        # 2. Ложная тревога (только если нет реальных аномалий рядом)
        if not active_in_radius and np.random.rand() < FALSE_ALARM_PROB:
            false_alarms = 1
            
        return detections, false_alarms

    def choose_target(self, global_map, step):
        """Выбор цели движения в зависимости от политики"""
        if self.policy == 'central':
            knowledge_map = global_map
        else:
            knowledge_map = self.local_map
            
        # Ищем ближайшую клетку, которую давно не видели (или не видели вообще)
        best_dist = float('inf')
        best_pos = self.pos
        
        # Если мы видим аномалию, идем к ней
        # (В упрощенной модели мы просто идем к самой "старой" клетке в знании)
        min_step = np.min(knowledge_map[knowledge_map >= 0]) if np.any(knowledge_map >= 0) else -1
        target_val = min_step
        
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                val = knowledge_map[x, y]
                if val == target_val or val == -1:
                    d = manhattan(self.pos, (x, y))
                    if d > 0 and d < best_dist:
                        best_dist = d
                        best_pos = (x, y)
                        
        self.target = best_pos

    def move(self):
        """Движение на 1 шаг к цели"""
        if self.target is None or self.pos == self.target:
            return
            
        dx = 0 if self.target[0] == self.pos[0] else (1 if self.target[0] > self.pos[0] else -1)
        dy = 0 if self.target[1] == self.pos[1] else (1 if self.target[1] > self.pos[1] else -1)
        
        # Двигаемся только по одной оси за шаг (чтобы не срезать углы, хотя тут препятствий нет)
        if np.random.rand() < 0.5 and dx != 0:
            new_pos = (self.pos[0] + dx, self.pos[1])
        elif dy != 0:
            new_pos = (self.pos[0], self.pos[1] + dy)
        elif dx != 0:
            new_pos = (self.pos[0] + dx, self.pos[1])
        else:
            new_pos = self.pos
            
        # Проверка границ
        if 0 <= new_pos[0] < GRID_SIZE and 0 <= new_pos[1] < GRID_SIZE:
            self.pos = new_pos
            self.moves += 1

class World:
    def __init__(self, seed, policy):
        np.random.seed(seed)
        self.policy = policy
        self.anomalies = []
        
        # Генерация аномалий (фиксированная для всех политик при одном seed)
        for i in range(NUM_ANOMALIES):
            pos = (np.random.randint(GRID_SIZE), np.random.randint(GRID_SIZE))
            start = np.random.randint(0, ANOMALY_START_MAX + 1)
            dur = np.random.randint(ANOMALY_LIFE_MIN, ANOMALY_LIFE_MAX + 1)
            self.anomalies.append(Anomaly(i, pos, start, dur))
            
        # Генерация агентов (начальные позиции)
        self.agents = []
        for i in range(NUM_AGENTS):
            pos = (np.random.randint(GRID_SIZE), np.random.randint(GRID_SIZE))
            self.agents.append(Agent(i, pos, policy))
            
        self.visited_by_agents = set()
        self.covered_by_sensors = set()

    def get_global_map(self):
        global_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int) - 1
        for a in self.agents:
            global_map = np.maximum(global_map, a.local_map)
        return global_map

    def exchange_messages(self):
        sent = 0
        delivered = 0
        for a in self.agents:
            if self.policy != 'distributed':
                continue
            for b in self.agents:
                if a.id != b.id and manhattan(a.pos, b.pos) <= COMM_RADIUS:
                    sent += 1
                    if np.random.rand() > MESSAGE_LOSS:
                        delivered += 1
                        # Обмен: берем максимум (самое свежее наблюдение)
                        a.local_map = np.maximum(a.local_map, b.local_map)
        return sent, delivered

    def run(self):
        coverage_times = {80: None, 90: None, 95: None}
        detections_count = 0
        false_alarms_count = 0
        detected_anomalies = set()
        repeated_detections = 0
        
        for step in range(HORIZON):
            # 1. Наблюдение
            for a in self.agents:
                self.visited_by_agents.add(a.pos)
                dets, f_alarms = a.sense(step, self.anomalies)
                false_alarms_count += f_alarms
                
                for d in dets:
                    if d.id not in detected_anomalies:
                        detected_anomalies.add(d.id)
                        d.detected = True
                        d.detection_step = step
                        detections_count += 1
                    else:
                        repeated_detections += 1
                        
            # 2. Покрытие (все клетки, которые были в радиусе датчиков)
            for a in self.agents:
                for x in range(max(0, a.pos[0]-SENSOR_RADIUS), min(GRID_SIZE, a.pos[0]+SENSOR_RADIUS+1)):
                    for y in range(max(0, a.pos[1]-SENSOR_RADIUS), min(GRID_SIZE, a.pos[1]+SENSOR_RADIUS+1)):
                        if manhattan(a.pos, (x, y)) <= SENSOR_RADIUS:
                            self.covered_by_sensors.add((x, y))
                            
            cov_pct = len(self.covered_by_sensors) / (GRID_SIZE * GRID_SIZE) * 100
            for threshold in [80, 90, 95]:
                if coverage_times[threshold] is None and cov_pct >= threshold:
                    coverage_times[threshold] = step

            # 3. Обмен сообщениями
            sent, delivered = 0, 0
            if step % COMM_PERIOD == 0 and step > 0:
                sent, delivered = self.exchange_messages()
                for a in self.agents:
                    a.sent_msgs += sent // NUM_AGENTS # Упрощенно
                    a.delivered_msgs += delivered // NUM_AGENTS

            # 4. Выбор цели
            global_map = self.get_global_map() if self.policy == 'central' else None
            for a in self.agents:
                a.choose_target(global_map, step)
                
            # 5. Движение
            if step % MOVE_PERIOD == 0 and step > 0:
                for a in self.agents:
                    a.move()

        # Финальный подсчет
        total_recall = len(detected_anomalies) / NUM_ANOMALIES
        total_events = detections_count + false_alarms_count
        precision = detections_count / total_events if total_events > 0 else 0.0
        
        total_moves = sum(a.moves for a in self.agents)
        total_sent = sum(a.sent_msgs for a in self.agents)
        cost = total_moves + 0.1 * total_sent

        return {
            'policy': self.policy,
            'coverage_pct': cov_pct,
            'visited_cells_pct': len(self.visited_by_agents) / (GRID_SIZE * GRID_SIZE) * 100,
            't80': coverage_times[80] if coverage_times[80] is not None else np.nan,
            't90': coverage_times[90] if coverage_times[90] is not None else np.nan,
            't95': coverage_times[95] if coverage_times[95] is not None else np.nan,
            'unique_detections': detections_count,
            'repeated_detections': repeated_detections,
            'false_alarms': false_alarms_count,
            'recall': total_recall,
            'precision': precision,
            'missed': NUM_ANOMALIES - len(detected_anomalies),
            'sent_msgs': total_sent,
            'cost': cost
        }

def main():
    all_results = []
    print("Запуск симуляции (30 seed × 3 политики)...")
    
    for seed in SEEDS:
        for policy in ['central', 'distributed', 'no_exchange']:
            world = World(seed, policy)
            res = world.run()
            res['seed'] = seed
            all_results.append(res)
            
    df = pd.DataFrame(all_results)
    df.to_csv('lab3_results.csv', index=False)
    print(f"Готово! Сохранено {len(df)} строк в lab3_results.csv")

if __name__ == '__main__':
    start = time.time()
    main()
    print(f"Время выполнения: {time.time() - start:.1f} сек.")