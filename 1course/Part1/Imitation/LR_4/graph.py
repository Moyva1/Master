import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import math

plt.rcParams['font.family'] = 'DejaVu Sans'

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(-1.8, 11.8)
ax.set_ylim(-4.2, 3.3)
ax.axis('off')

# ============================================================
# Состояния: позиции и подписи
# ============================================================
state_pos = {
    'normal':      (1.0, 1.5),
    'degraded':    (5.0, 1.5),
    'failed':      (9.0, 1.5),
    'maintenance': (5.0, -1.5),
}
state_info = {
    'normal':      ('#d5f5e3', 'NORMAL\n(норма)'),
    'degraded':    ('#fcf3cf', 'DEGRADED\n(деградация)'),
    'failed':      ('#fadbd8', 'FAILED\n(отказ)'),
    'maintenance': ('#d6eaf8', 'MAINTENANCE\n(плановое обсл.)'),
}

box_w, box_h = 2.4, 1.2

for name, (x, y) in state_pos.items():
    color, label = state_info[name]
    box = FancyBboxPatch(
        (x - box_w / 2, y - box_h / 2), box_w, box_h,
        boxstyle="round,pad=0.05,rounding_size=0.25",
        linewidth=2.5, edgecolor='#333', facecolor=color,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha='center', va='center',
            fontsize=11.5, fontweight='bold', zorder=3)

# ============================================================
# Вспомогательные функции
# ============================================================
def edge_pts(src, dst, pad=0.05):
    """Точки на границах прямоугольников src и dst в направлении друг друга."""
    x1, y1 = state_pos[src]
    x2, y2 = state_pos[dst]
    dx, dy = x2 - x1, y2 - y1
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-9:
        return x1, y1, x2, y2
    ux, uy = dx / dist, dy / dist
    hw, hh = box_w / 2 + pad, box_h / 2 + pad
    t = min(
        hw / abs(ux) if abs(ux) > 1e-9 else float('inf'),
        hh / abs(uy) if abs(uy) > 1e-9 else float('inf'),
    )
    return x1 + ux * t, y1 + uy * t, x2 - ux * t, y2 - uy * t

def connect(src, dst, label, rad=0.0, lpos=0.5, loff=(0, 0.4),
            color='#2c3e50', linestyle='-', label_color='black',
            fontsize=9.5, lw=2.2):
    sx, sy, ex, ey = edge_pts(src, dst)
    arrow = FancyArrowPatch(
        (sx, sy), (ex, ey),
        arrowstyle='-|>', mutation_scale=28,
        connectionstyle=f'arc3,rad={rad}',
        linewidth=lw, color=color, zorder=1,
        linestyle=linestyle,
    )
    ax.add_patch(arrow)

    x1, y1 = state_pos[src]
    x2, y2 = state_pos[dst]
    lx = x1 + (x2 - x1) * lpos + loff[0]
    ly = y1 + (y2 - y1) * lpos + loff[1]
    ax.text(lx, ly, label, ha='center', va='center', fontsize=fontsize,
            zorder=4, color=label_color,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor=color, lw=0.8, alpha=0.95))

# ============================================================
# Естественные переходы (одинаковы для обеих политик)
# ============================================================
connect('normal', 'degraded',
        'λ_deg = 0.008 / ч\n(пуассоновский поток)',
        loff=(0, 0.65))

connect('degraded', 'failed',
        'p_fail = 1 − e^(−0.010)\nза 1 час',
        loff=(0, 0.65))

connect('failed', 'normal',
        'аварийный ремонт:\nexp(ср. 10 ч)',
        rad=0.25, lpos=0.5, loff=(0, -1.0))

# ============================================================
# Переходы по предиктивной политике (штриховые)
# ============================================================
connect('normal', 'maintenance',
        'предикт.:\n4 срабатывания > θ',
        rad=0.25, lpos=0.5, loff=(-1.9, 0.5),
        color='#2e86c1', linestyle='--', label_color='#1a5490')

connect('degraded', 'maintenance',
        'предикт.:\n4 срабатывания > θ',
        rad=-0.15, lpos=0.5, loff=(1.9, 0.5),
        color='#2e86c1', linestyle='--', label_color='#1a5490')

connect('maintenance', 'normal',
        'возврат в норму:\nплановое 5 ч',
        rad=-0.25, lpos=0.5, loff=(0, 0.3),
        color='#2e86c1', linestyle='--', label_color='#1a5490')

# ============================================================
# Примечание про задержку 40 ч
# ============================================================
ax.text(5.0, -3.3,
        'После любого обслуживания (планового 5 ч или аварийного ремонта exp(10 ч)) действует задержка 40 ч:\n'
        'новые срабатывания детектора в этот период не запускают обслуживание.',
        ha='center', va='center', fontsize=9.5, style='italic', color='#555',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#f8f9fa',
                  edgecolor='#bbb'))

# ============================================================
# Легенда
# ============================================================
legend_elements = [
    Line2D([0], [0], color='#2c3e50', lw=2.5,
           label='Естественные переходы (обе политики)'),
    Line2D([0], [0], color='#2e86c1', lw=2.5, linestyle='--',
           label='Переходы по предиктивной политике'),
]
ax.legend(handles=legend_elements, loc='lower right',
          bbox_to_anchor=(0.99, 0.02), fontsize=9.5, framealpha=0.95)

plt.title('Диаграмма состояний и переходов учебного прототипа цифрового двойника',
          fontsize=13.5, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('lab4_state_diagram.png', dpi=300, bbox_inches='tight')
plt.show()
print("Готово: lab4_state_diagram.png")