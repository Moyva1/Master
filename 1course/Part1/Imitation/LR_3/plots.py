import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import task as lab3  # Импортируем ваш файл task.py как lab3
from task import World, GRID_SIZE, NUM_AGENTS

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def plot_coverage_over_time():
    print("Построение графика покрытия во времени...")
    seed = 2700
    policies = ['central', 'distributed', 'no_exchange']
    colors = ['blue', 'green', 'red']
    labels = ['Центральная', 'Распределенная', 'Без обмена']
    
    plt.figure()
    for policy, color, label in zip(policies, colors, labels):
        world = World(seed, policy)
        coverage_history = []
        
        for step in range(lab3.HORIZON):
            for a in world.agents:
                world.visited_by_agents.add(a.pos)
                a.sense(step, world.anomalies)
                
            for a in world.agents:
                for dx, dy in lab3.SENSOR_OFFSETS:
                    nx, ny = a.pos[0] + dx, a.pos[1] + dy
                    if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE:
                        world.covered_by_sensors.add((nx, ny))
            
            cov = len(world.covered_by_sensors) / (GRID_SIZE**2) * 100
            coverage_history.append(cov)
            
            if step % lab3.MOVE_PERIOD == 0 and step > 0:
                global_map = world.get_global_map() if policy == 'central' else None
                for a in world.agents:
                    a.choose_target(global_map, step)
                    a.move()
                    
        plt.plot(range(lab3.HORIZON), coverage_history, label=label, color=color, linewidth=2)

    plt.axhline(y=80, color='gray', linestyle='--', alpha=0.7, label='Порог 80%')
    plt.axhline(y=90, color='black', linestyle=':', alpha=0.7, label='Порог 90%')
    plt.title('Динамика покрытия территории (seed=2700)')
    plt.xlabel('Шаг симуляции')
    plt.ylabel('Покрытие датчиками, %')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('lab3_plot_coverage_time.png', dpi=300)
    plt.close()

def plot_coverage_map():
    print("Построение карты покрытия...")
    seed = 2700
    policy = 'distributed' 
    world = World(seed, policy)
    world.run() 
    
    grid_map = np.zeros((GRID_SIZE, GRID_SIZE))
    for (x, y) in world.covered_by_sensors:
        grid_map[x, y] = 1
        
    plt.figure(figsize=(8, 8))
    plt.imshow(grid_map.T, cmap='Blues', origin='lower', vmin=0, vmax=1)
    
    for a in world.anomalies:
        color = 'red' if a.detected else 'orange'
        marker = 'x' if a.detected else 'o'
        plt.scatter(a.pos[0], a.pos[1], c=color, marker=marker, s=100, 
                    label='Обнаружена' if a.detected and color=='red' else 'Пропущена' if not a.detected else "")
        
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    plt.title(f'Карта покрытия датчиками (Распределенная, seed={seed})')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig('lab3_plot_map.png', dpi=300)
    plt.close()

def plot_sensitivity():
    print("Построение графика чувствительности к радиусу связи (займет около 10 сек)...")
    radii = [1, 2, 3, 4, 5, 6, 7, 8]
    recalls = []
    costs = []
    
    orig_radius = lab3.COMM_RADIUS
    
    for r in radii:
        lab3.COMM_RADIUS = r
        r_recalls = []
        r_costs = []
        
        for seed in range(2700, 2705): # 5 seed для скорости
            world = World(seed, 'distributed')
            res = world.run()
            r_recalls.append(res['recall'])
            r_costs.append(res['cost'])
            
        recalls.append(np.mean(r_recalls))
        costs.append(np.mean(r_costs))
        
    lab3.COMM_RADIUS = orig_radius 
    
    fig, ax1 = plt.subplots()
    
    color = 'tab:red'
    ax1.set_xlabel('Радиус связи (клетки)')
    ax1.set_ylabel('Средний Recall', color=color)
    ax1.plot(radii, recalls, marker='o', color=color, linewidth=2, label='Recall')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Средние затраты (Cost)', color=color)  
    ax2.plot(radii, costs, marker='s', color=color, linewidth=2, linestyle='--', label='Cost')
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('Анализ чувствительности: влияние радиуса связи')
    fig.tight_layout()
    plt.savefig('lab3_plot_sensitivity.png', dpi=300)
    plt.close()

if __name__ == '__main__':
    plot_coverage_over_time()
    plot_coverage_map()
    plot_sensitivity()
    print("Готово! Все 3 графика сохранены в папку с проектом.")