import numpy as np
import matplotlib.pyplot as plt
import json
import warnings
from scipy import integrate

# Приховуємо попередження про інтегрування
warnings.filterwarnings('ignore')

n = 10
N = 100 * n

def f(t):
    """
    Функція f(t) = t^(2n) = t^20 для n=10
    """
    return t ** (2 * n)

def fourier_integral_term_k(k, T):
    """
    Підпрограма для обчислення k-го члена інтегралу Фур'є
    
    F(wk) = Re F(wk) + j Im F(wk) = ∫[-N to N] f(t) e^(-jwkt) dt
    
    де:
    - wk = 2πk/T - кутова частота
    - e^(-jwkt) = cos(wkt) - j*sin(wkt)
    
    Тому:
    - Re F(wk) = ∫[-N to N] f(t) * cos(wk*t) dt
    - Im F(wk) = -∫[-N to N] f(t) * sin(wk*t) dt
    
    Параметри:
        k: індекс частоти (k = 0, 1, 2, ...)
        T: період
    
    Повертає:
        F_wk: комплексне число (Re F(wk) + j Im F(wk))
    """
    wk = 2 * np.pi * k / T
    
    def integrand_real(t):
        return f(t) * np.cos(wk * t)
    
    def integrand_imag(t):
        # e^(-jwkt) = cos(wkt) - j*sin(wkt)
        # Тому Im F(wk) = -∫ f(t) * sin(wk*t) dt
        return -f(t) * np.sin(wk * t)
    
    Re_F_wk, _ = integrate.quad(integrand_real, -N, N, limit=5000, epsabs=1e-10, epsrel=1e-10)
    Im_F_wk, _ = integrate.quad(integrand_imag, -N, N, limit=5000, epsabs=1e-10, epsrel=1e-10)
    
    # Для парної функції f(t) = t^20, інтеграл від sin має бути нулем
    # через симетрію (парна * непарна = непарна, інтеграл від непарної = 0)
    
    F_wk = Re_F_wk + 1j * Im_F_wk
    
    return F_wk

def amplitude_spectrum(F_wk):
    """
    Підпрограма для обчислення спектру амплітуд
    
    |F(wk)| = √((Re F(wk))² + (Im F(wk))²)
    
    Параметри:
        F_wk: комплексне число або масив комплексних чисел
    
    Повертає:
        |F_wk|: амплітудний спектр
    """
    return np.abs(F_wk)

def compute_fourier_transform_for_T(T, k_max=100):
    """
    Обчислює перетворення Фур'є для заданого періоду T
    
    Параметри:
        T: період
        k_max: максимальне значення k для обчислення
    
    Повертає:
        k_values: масив значень k
        wk_values: масив значень wk = 2πk/T
        F_wk_values: масив комплексних значень F(wk)
        Re_F_wk_values: масив дійсних частин
        Im_F_wk_values: масив уявних частин
        amplitude_values: масив амплітуд
    """
    k_values = np.arange(0, k_max + 1)
    wk_values = 2 * np.pi * k_values / T
    
    F_wk_values = np.zeros(len(k_values), dtype=complex)
    Re_F_wk_values = np.zeros(len(k_values))
    Im_F_wk_values = np.zeros(len(k_values))
    amplitude_values = np.zeros(len(k_values))
    
    for i, k in enumerate(k_values):
        F_wk = fourier_integral_term_k(k, T)
        F_wk_values[i] = F_wk
        Re_F_wk_values[i] = np.real(F_wk)
        Im_F_wk_values[i] = np.imag(F_wk)
        amplitude_values[i] = amplitude_spectrum(F_wk)
    
    return k_values, wk_values, F_wk_values, Re_F_wk_values, Im_F_wk_values, amplitude_values

def plot_fourier_results(T_values, results_dict):
    """
    Побудова графіків Re F(wk) та |F(wk)| для різних значень T
    
    Параметри:
        T_values: список значень періоду T
        results_dict: словник з результатами для кожного T
    """
    num_T = len(T_values)
    fig, axes = plt.subplots(num_T, 2, figsize=(16, 4 * num_T))
    
    if num_T == 1:
        axes = axes.reshape(1, -1)
    
    for idx, T in enumerate(T_values):
        k_vals = np.array(results_dict[T]['k_values'])
        wk_vals = np.array(results_dict[T]['wk_values'])
        Re_F = np.array(results_dict[T]['Re_F_wk'])
        amplitude = np.array(results_dict[T]['amplitude'])
        
        # Визначаємо обмеження для wk залежно від T
        if T <= 16:
            wk_max = 20
        else:
            wk_max = 5
        
        # Фільтруємо дані за обмеженням wk
        mask = (wk_vals >= 0) & (wk_vals <= wk_max)
        wk_vals_filtered = wk_vals[mask]
        Re_F_filtered = Re_F[mask]
        amplitude_filtered = amplitude[mask]
        
        # Графік Re F(wk)
        ax1 = axes[idx, 0]
        ax1.plot(wk_vals_filtered, Re_F_filtered, 'b-', linewidth=2, label=f'Re F(wk), T={T}')
        ax1.set_xlabel('wk (кутова частота)')
        ax1.set_ylabel('Re F(wk)')
        ax1.set_title(f'Дійсна частина F(wk) для T = {T}')
        ax1.set_xlim(0, wk_max)
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Графік |F(wk)|
        ax2 = axes[idx, 1]
        ax2.plot(wk_vals_filtered, amplitude_filtered, 'r-', linewidth=2, label=f'|F(wk)|, T={T}')
        ax2.set_xlabel('wk (кутова частота)')
        ax2.set_ylabel('|F(wk)|')
        ax2.set_title(f'Спектр амплітуд |F(wk)| для T = {T}')
        ax2.set_xlim(0, wk_max)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('fourier_integral_transform.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Графіки збережено: fourier_integral_transform.png")

# ============================================================================
# ОСНОВНА ПРОГРАМА
# ============================================================================

print("=" * 80)
print("ЛАБОРАТОРНА РОБОТА №4: ІНТЕГРАЛЬНЕ ПЕРЕТВОРЕННЯ ФУР'Є (ІПФ)")
print("=" * 80)
print(f"Номер студента: n = {n}")
print(f"N = 100 * n = {N}")
print(f"Функція f(t) = t^(2n) = t^{2*n}")
print()

T_values = [4, 8, 16, 32, 64, 128]
results_dict = {}

# ЗАВДАННЯ 1: Обчислення k-го члена інтегралу Фур'є
print("ЗАВДАННЯ 1: Обчислення k-го члена інтегралу Фур'є")
print("-" * 80)
print("Тестування функції fourier_integral_term_k для k=0, k=1, k=2 при T=4:")
print(f"{'k':<5} {'Re F(wk)':<25} {'Im F(wk)':<25} {'|F(wk)|':<25}")
print("-" * 80)
for test_k in [0, 1, 2]:
    F_test = fourier_integral_term_k(test_k, T=4)
    Re_val = np.real(F_test)
    Im_val = np.imag(F_test)
    Amp_val = amplitude_spectrum(F_test)
    print(f"{test_k:<5} {Re_val:<25.6e} {Im_val:<25.6e} {Amp_val:<25.6e}")
print()

# ЗАВДАННЯ 2: Обчислення спектру амплітуд
print("ЗАВДАННЯ 2: Обчислення спектру амплітуд")
print("-" * 80)
print("Функція amplitude_spectrum готова до використання")
print()

# ЗАВДАННЯ 3: Побудова графіків
print("ЗАВДАННЯ 3: Побудова графіків")
print("-" * 80)

for T in T_values:
    print(f"Обчислення для T = {T}...")
    k_vals, wk_vals, F_wk_vals, Re_F_vals, Im_F_vals, amp_vals = compute_fourier_transform_for_T(T, k_max=100)
    
    results_dict[T] = {
        'k_values': k_vals.tolist(),
        'wk_values': wk_vals.tolist(),
        'F_wk_values': [{'real': float(np.real(f)), 'imag': float(np.imag(f))} for f in F_wk_vals],
        'Re_F_wk': Re_F_vals.tolist(),
        'Im_F_wk': Im_F_vals.tolist(),
        'amplitude': amp_vals.tolist()
    }
    print(f"Завершено обчислення для T = {T}\n")

print("Побудова графіків...")
plot_fourier_results(T_values, results_dict)

# Виведення таблиці значень
print("\n" + "=" * 80)
print("ТАБЛИЦЯ ЗНАЧЕНЬ Re F(wk) та Im F(wk)")
print("=" * 80)

for T in T_values:
    print(f"\nT = {T}:")
    print("-" * 100)
    print(f"{'k':<6} {'wk':<15} {'Re F(wk)':<25} {'Im F(wk)':<25} {'|F(wk)|':<25}")
    print("-" * 100)
    
    k_vals = np.array(results_dict[T]['k_values'])
    wk_vals = np.array(results_dict[T]['wk_values'])
    Re_F = np.array(results_dict[T]['Re_F_wk'])
    Im_F = np.array(results_dict[T]['Im_F_wk'])
    amplitude = np.array(results_dict[T]['amplitude'])
    
    # Визначаємо обмеження для відображення
    if T <= 16:
        wk_max = 20
        max_k_display = min(len([w for w in wk_vals if w <= wk_max]), len(k_vals))
    else:
        wk_max = 5
        max_k_display = min(len([w for w in wk_vals if w <= wk_max]), len(k_vals))
    
    # Фільтруємо дані
    mask = wk_vals <= wk_max
    k_vals_filtered = k_vals[mask]
    wk_vals_filtered = wk_vals[mask]
    Re_F_filtered = Re_F[mask]
    Im_F_filtered = Im_F[mask]
    amplitude_filtered = amplitude[mask]
    
    # Виводимо всі відфільтровані значення
    for i in range(len(k_vals_filtered)):
        print(f"{int(k_vals_filtered[i]):<6} {wk_vals_filtered[i]:<15.6f} "
              f"{Re_F_filtered[i]:<25.6e} {Im_F_filtered[i]:<25.6e} {amplitude_filtered[i]:<25.6e}")

# Збереження результатів
output_data = {
    'student_number': n,
    'N': N,
    'function': f't^(2n) = t^{2*n}',
    'T_values': T_values,
    'results': results_dict
}

with open('lab4_results.json', 'w', encoding='utf-8') as f:
    json.dump(output_data, f, indent=4, ensure_ascii=False)

print()
print("=" * 80)
print("Результати збережено: lab4_results.json")
print("=" * 80)
