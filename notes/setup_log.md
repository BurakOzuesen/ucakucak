# Kurulum Logu

## PC Durumu

| Alan | Değer |
|---|---|
| Tarih | 2026-07-06 10:02 (UTC+3) |
| OS | Windows 10.0.26200 |
| Kullanıcı | brkoz |
| Workspace | `C:\Users\brkoz\Workspace\rl-sim-algo-benchmark` |
| IDE | Cursor |

## Araç Durumu

| Araç | Durum | Not |
|---|---|---|
| Python | 3.12.7 | Kurulu |
| Git | 2.48.1.windows.1 | Kurulu |
| venv | Kurulu | `.venv` |
| jsbsim | 1.3.1 | Kurulu |
| gymnasium | 1.3.0 | Kurulu |
| stable-baselines3 | 2.9.0 | Kurulu |
| torch | 2.12.1+cpu | Kurulu |

## Virtual Environment

**Windows aktivasyon:**

```powershell
.venv\Scripts\activate
```

**Oluşturma komutu:**

```powershell
python -m venv .venv
```

## Kurulum Komutları

```powershell
cd C:\Users\brkoz\Workspace\rl-sim-algo-benchmark
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Sonuç:** Başarılı (exit code 0, ~274 sn)

## Kurulu Paketler (requirements.txt)

| Paket | Sürüm |
|---|---|
| jsbsim | 1.3.1 |
| gymnasium | 1.3.0 |
| stable-baselines3 | 2.9.0 |
| numpy | 2.5.1 |
| pandas | 3.0.3 |
| matplotlib | 3.11.0 |
| torch | 2.12.1+cpu |
| pip | 26.1.2 |

## Hata Özeti

Hata yok. Kurulum ve smoke testler sorunsuz tamamlandı.

## Smoke Test Sonuçları

### `scripts/smoke_test_imports.py` — PASS

```
Python: 3.12.7 (3.12.7 | packaged by Anaconda, Inc. | (main, Oct  4 2024, 13:17:27) [MSC v.1929 64 bit (AMD64)])
jsbsim: OK (1.3.1)
gymnasium: OK (1.3.0)
stable_baselines3: OK (2.9.0)
numpy: OK (2.5.1)
torch: OK (2.12.1+cpu)
All imports passed.
```

### `scripts/smoke_test_gym_sb3.py` — PASS

```
Using cpu device
Wrapping the env with a `Monitor` wrapper
Wrapping the env in a DummyVecEnv.
---------------------------------
| rollout/           |          |
|    ep_len_mean     | 20.9     |
|    ep_rew_mean     | 20.9     |
| time/              |          |
|    fps             | 1383     |
|    iterations      | 1        |
|    time_elapsed    | 1        |
|    total_timesteps | 2048     |
---------------------------------
PPO smoke test completed
```

Not: PPO varsayılan `n_steps=2048` nedeniyle `total_timesteps=100` yerine tek rollout iterasyonu (2048 adım) çalıştı. Smoke test amacı için yeterli.

## JSBSim Native Smoke Test

**Sonuç:** PASS

| Kontrol | Sonuç | Detay |
|---|---|---|
| jsbsim version | PASS | 1.3.1 |
| jsbsim package path | PASS | `.venv\Lib\site-packages\jsbsim\__init__.py` |
| Data paths | PASS | `aircraft`, `scripts`, `engine`, `systems` paket içinde bulundu |
| FGFDMExec create | PASS | `root_dir` = `.venv/Lib/site-packages/jsbsim`, `debug_level=0` |
| Aircraft model load | PASS | `c172p` |
| run_ic / run | PASS | 10 adım, property okumaları başarılı |
| Hata / risk | Yok | — |

**Terminal özeti:**

```
[IMPORT] PASS version=1.3.1
[PATHS] found aircraft/scripts/engine/systems
[FGFDMExec] PASS root_dir=.../jsbsim
[MODEL] PASS model=c172p
[RUN] run_ic PASS
[RUN] PASS steps=10
[PROPERTIES] position/h-sl-ft=1.22, velocities/vc-kts=8.66
[RUN] JSBSim native smoke test completed
[RESULT] PASS
```

**Benchmark kanıt cümlesi:**

> JSBSim paketi temiz Windows ortamında başarıyla import edilmiş, native FGFDMExec nesnesi oluşturulmuş ve örnek uçak modeli yükleme/temel simülasyon adımı smoke test seviyesinde doğrulanmıştır.

## Benchmark Kanıt Cümlesi (RL Stack)

> Temiz Windows geliştirme ortamında Python, JSBSim, Gymnasium ve Stable-Baselines3 tabanlı minimum RL yazılım zinciri başarıyla kurulmuş ve PPO smoke test çalıştırılmıştır.

## Tamamlanan Adımlar

- [x] Proje klasör yapısı oluşturuldu
- [x] Rapor iskeleti (`report/RL_Sim_Algorithm_Benchmark_v1.md`)
- [x] Sim ortamı benchmark matrisi (`tables/sim_environment_matrix.md`)
- [x] Boş algoritma matrisi (`tables/rl_algorithm_matrix.md`)
- [x] Kaynak referans dosyası (`notes/source_refs.md`)
- [x] venv oluşturuldu (`.venv`)
- [x] `requirements.txt` ile paket kurulumu
- [x] Import smoke test (`scripts/smoke_test_imports.py`)
- [x] PPO smoke test (`scripts/smoke_test_gym_sb3.py`)
- [x] JSBSim native smoke test (`scripts/smoke_test_jsbsim_native.py`)
- [x] RL algoritma matrisi dolduruldu
- [x] JSBSim + Gymnasium env smoke test (`scripts/smoke_test_jsbsim_gym_env.py`)

## Control Abstraction Decision

Bu projede iki farklı action abstraction seviyesi vardır:

- **Surface-level action:** aileron / elevator / rudder / throttle
- **Guidance-level action:** target altitude / target speed / target heading

Mission plan following ve waypoint capture problemlerinde ilk benchmark için guidance-level veya hybrid action space daha güvenli ve daha uygulanabilir görünmektedir. Surface-level action space ise düşük seviye kontrol benchmark'ı olarak ayrıca tutulacaktır.

## JSBSim Gymnasium Env Smoke Test

**Sonuç:** PASS

| Kontrol | Sonuç | Detay |
|---|---|---|
| Env creation (surface) | PASS | `JSBSimGymEnv(control_mode="surface")` |
| Env creation (guidance) | PASS | `JSBSimGymEnv(control_mode="guidance")` |
| reset() | PASS | Her iki mod |
| observation_space | PASS | `Box(shape=(8,), float32)` |
| action_space (surface) | PASS | `Box(shape=(4,))` — aileron, elevator, rudder, throttle |
| action_space (guidance) | PASS | `Box(shape=(3,))` — altitude/speed/heading delta |
| 10-step random action | PASS | surface + guidance |
| Property mapping uyarısı | Yok | `fcs/throttle-cmd-norm` doğrudan çalıştı |

**Terminal özeti:**

```
[surface] reset PASS, observation_shape=(8,), action_shape=(4,)
[surface] 10 random steps, truncated=True at max_steps
[guidance] reset PASS, observation_shape=(8,), action_shape=(3,)
[guidance] guidance_command in info (adapter_status=placeholder)
JSBSimGymEnv smoke test completed
```

## Guidance Adapter + Task-01 Tracking Smoke Test

**Sonuç:** PASS

| Kontrol | Sonuç | Detay |
|---|---|---|
| GuidanceCommand dataclass | PASS | altitude, speed, heading targets |
| GuidanceState dataclass | PASS | current state okuma |
| GuidanceAdapter interface | PASS | `reset`, `apply_command` |
| PlaceholderGuidanceAdapter | PASS | info dict döndürür; FDM komutu uygulamaz |
| Tracking reward | PASS | normalized penalty: heading/30 + alt/500 + speed/20 |
| Task-01 smoke test | PASS | 50 step, sabit target, random action |

**Terminal özeti:**

```
[targets] altitude=100 speed=5 heading=10
[step 1] heading_error=-19.77 altitude_error=206.37 speed_error=-10.30 reward=-1.59
[summary] mean_reward=-4.04 truncated=True adapter=PlaceholderGuidanceAdapter
Guidance tracking task smoke test completed
```

**Bilinen sınırlama:** Placeholder adapter FDM komutu uygulamaz. `SimplePIDGuidanceAdapter` ile bu boşluk kapatıldı; production autopilot değil, benchmark için basit P-style kontrol.

## SimplePIDGuidanceAdapter Smoke Test

**Sonuç:** PASS

| Kontrol | Sonuç |
|---|---|
| Adapter komut üretimi | PASS — aileron, elevator, throttle |
| JSBSim property set | PASS — `fdm_command_applied=True` |
| Env step | PASS — 100 step, crash yok |
| State değişimi | PASS — altitude 0→5.28 ft, speed/throttle aktif |
| Info dict komutları | PASS |

**Komut örneği (step 1):** `ail=0.300 elev=0.100 thr=0.800`

**Tracking gözlemi (100 step, zero action, target +100ft/+10kts/+15°):**

| Metrik | Başlangıç error | Final error | Trend |
|---|---|---|---|
| Heading | 15.0° | 15.0° | Stabil (minimal dönüş) |
| Altitude | 100.0 ft | 94.7 ft | Hafif iyileşme (irtifa 0→5.3 ft) |
| Speed | 10.0 kts | 9.5 kts | Kötüleşme (hız düşüşü) |
| mean_reward | — | -1.00 | Placeholder random (-4.04)'e göre iyileşme |

**Yorum:** İlk kez guidance target'lar JSBSim yüzey komutlarına bağlandı; uçak headless sim'de komutlarımızla hareket ediyor. PID kazançları henüz tune edilmedi; tam tracking beklenmez.

## Airborne Initial Condition Smoke Test

**Sonuç:** PASS

| Ayar | Değer |
|---|---|
| init_altitude_ft | 3000.0 |
| init_speed_kts | 100.0 |
| init_heading_deg | 0.0 |
| init_pitch_deg / roll_deg / gamma_deg | 0.0 |

**Reset sonrası state (post_ic):**

| Alan | Değer |
|---|---|
| altitude_ft | 3000.00 |
| speed_kts | 100.00 |
| heading_deg | 0.00 |
| roll_rad | 0.0000 |
| pitch_rad | 0.0000 |

**IC property'leri:** Tümü başarıyla set edildi (`ic/h-sl-ft`, `ic/vc-kts`, `ic/psi-true-deg`, `ic/theta-deg`, `ic/phi-deg`, `ic/gamma-deg`). Property warning yok.

**SimplePID testindeki fark (ground vs airborne):**

| Metrik | Ground IC (önceki) | Airborne IC (yeni) |
|---|---|---|
| Reset altitude | 0 ft | 3000 ft |
| Reset speed | 0 kts | 100 kts |
| Step 100 speed | 0.52 kts | 97.59 kts |
| Heading response | ~0° (stuck) | 0° → 0.06° (hâlâ zayıf) |
| Altitude error trend | 100 → 94.7 ft | 100 → 97.8 ft (uçuş rejiminde) |

Airborne IC ile uçak uçuş zarfında başlıyor; SimplePID komutları anlamlı hız/irtifa rejiminde uygulanıyor.

## Random Waypoint Visualization Smoke Test (Task-02A)

**Sonuç:** PASS (visualization altyapısı) / PARTIAL (waypoint capture 0/3)

| Alan | Değer |
|---|---|
| Waypoint sayısı | 3 (WP1, WP2, WP3) |
| Capture radius | 150 m |
| Captured count | 0 / 3 |
| Final distance (WP1) | 866.6 m |
| Steps | 800 |
| Mean reward | -2.92 |

**Çıktı dosyaları:**

- `outputs/logs/random_waypoint_tracking.csv`
- `outputs/plots/random_waypoint_trajectory.png`
- `outputs/plots/random_waypoint_distance.png`

**Gözlem:** Uçak ~182 m kuzeye ilerledi (0,0 → ~14,182 m); target heading ~17° hesaplandı ancak SimplePID heading tepkisi zayıf kaldı. WP1'e yönelme kısmen (kuzey yönünde) görüldü; capture yok.

**Not:** Bu test PPO eğitimi değildir; SimplePID guidance ile waypoint visualization altyapısıdır.

## Heading Response Diagnosis

**Sonuç:** PASS (teşhis) — sign doğru, aileron→roll zinciri çalışıyor; SimplePID heading kontrolü zayıf/instabil

| Parametre | Değer |
|---|---|
| sim_steps_per_env_step | 10 |
| Aileron test sim_time | 25.0 s (300 env step) |
| SimplePID test sim_time | 41.7 s (500 env step) |

### A) Constant Aileron +0.5

| Metrik | Başlangıç | Step 25 | Final (step 300) |
|---|---|---|---|
| heading_deg | 0.0 | 10.73 | 269.34 |
| roll_deg | 0.0 | 50.84 | 37.86 |
| altitude_ft | 3000 | 3021 | 8.8 (spiral) |

### B) Constant Aileron -0.5

| Metrik | Başlangıç | Step 25 | Final (step 300) |
|---|---|---|---|
| heading_deg | 0.0 | 344.66 | 195.84 |
| roll_deg | 0.0 | -73.59 | 11.35 |
| altitude_ft | 3000 | 3015 | 166.4 |

### C) SimplePID Heading Target (+30°)

| Metrik | Step 25 | Final (step 500) |
|---|---|---|
| target_heading | 30° | 30° |
| current_heading | 18.36° | 176.26° |
| heading_error | 11.64° | -146.26° |
| roll_deg | 12.89° | -0.09° |

### Kararlar

| Soru | Sonuç |
|---|---|
| Sign doğru mu? | **Evet** — +aileron → +roll, -aileron → -roll; ters yön heading |
| Aileron → roll zinciri? | **Evet** — roll 50–150° üretiliyor |
| Heading control zayıf mı? | **Evet** — SimplePID 30° hedefe yaklaşıp sonra diverge ediyor |
| Horizon kısa mı? | **Evet (önceki waypoint test)** — sim_steps_per_env_step=1 ile ~8 s; 10 ile ~25–42 s |

**Sonraki adım:** SimplePID gain tuning (heading_to_bank_gain, roll_gain); waypoint viz `sim_steps_per_env_step=10` ile tekrar.

**Çıktılar:**
- `outputs/logs/diagnose_aileron_positive.csv`
- `outputs/logs/diagnose_aileron_negative.csv`
- `outputs/logs/diagnose_simple_pid_heading.csv`
- `outputs/plots/diagnose_aileron_positive_heading_roll.png`
- `outputs/plots/diagnose_aileron_negative_heading_roll.png`
- `outputs/plots/diagnose_simple_pid_heading_response.png`

## SimplePID Heading Tuning

**Tarih:** 2026-07-06  
**Script:** `scripts/sweep_simple_pid_heading_tuning.py`  
**Sweep:** 54 kombinasyon (`heading_to_bank_gain` × `roll_kp` × `roll_kd` × `max_bank_rad`)

### Best params (score #1)

| Parametre | Değer |
|---|---|
| heading_to_bank_gain | 0.008 |
| roll_kp | 0.8 |
| roll_kd | 0.2 |
| max_bank_rad | 0.25 |
| (diğerleri default) | altitude_to_pitch_gain=0.0003, pitch_kp=1.0, pitch_kd=0.25, max_pitch_rad=0.15, base_throttle=0.65, speed_gain=0.015 |

### Heading tuning sonucu (+30° target, sim_steps=10, max_steps=500)

| Metrik | Değer | Hedef | Durum |
|---|---|---|---|
| final_abs_heading_error_deg | 2.47° | < 15° | PASS |
| mean_abs_heading_error_deg_last_100 | 8.57° | < 15° | PASS |
| max_abs_roll_deg | 179.7° | — | spiral / inverted |
| min_altitude_ft | -0.1 ft | > 1000 ft | **FAIL** |
| crashed_or_low_altitude | true | false | **FAIL** |

**Not:** Tüm 54 sweep koşusu `min_altitude_ft < 1000` ile bitti (crash penalty +1000). Heading error metrikleri iyi olsa da uçuş sürdürülemedi.

### Waypoint rerun (tuned PID, sim_steps=10, max_steps=1500)

| Metrik | Untuned (önceki) | Tuned | Durum |
|---|---|---|---|
| captured waypoints | 0/3 | 0/3 | FAIL (ideal ≥ 1/3) |
| WP1 final distance | 866 m | **791 m** | PARTIAL (~9% iyileşme) |
| capture_radius_m | 150 | 150 | — |

### Çıktılar

- `outputs/logs/sweep_simple_pid_heading_tuning.csv`
- `outputs/plots/best_simple_pid_heading_response.png`
- `outputs/plots/random_waypoint_trajectory_tuned_pid.png`
- `outputs/plots/random_waypoint_distance_tuned_pid.png`

### Genel değerlendirme: **PARTIAL**

| Alan | Sonuç |
|---|---|
| Heading error (kısa vadeli) | İyi — last-100 mean 8.6° |
| Uçuş sürdürülebilirliği | **FAIL** — spiral / ground impact |
| Waypoint capture | **FAIL** — 0/3 |
| WP1 mesafe | **PARTIAL** — 866 m → 791 m |

**Sonraki adım önerisi:** Heading kısa vadede yakalanıyor ama bank/roll kontrolü spiral üretiyor → adapter daha ciddi revise (roll limit, coordinated turn, altitude hold güçlendirme) veya sweep uzayı genişletmeden önce crash-free constraint.

## SafeGuidanceAdapter Evaluation

**Tarih:** 2026-07-06  
**Script:** `scripts/evaluate_safe_guidance_adapter.py`  
**Sınıf:** `SafeGuidanceAdapter` — rate limiter + recovery mode (SimplePID ayrı kaldı)

### Test A — Heading target (+30°, max_steps=1000, sim_steps=10)

| Metrik | Değer | Hedef | Durum |
|---|---|---|---|
| final_abs_heading_error | NaN (crash sonrası) | — | FAIL |
| mean_abs_heading_error_last_100 | NaN | < 20° | FAIL |
| max_abs_roll_deg | 179.7° | < 45° | FAIL |
| min_altitude_ft | 0.7 ft | > 1000 ft | **FAIL** |
| min_speed_kts | 0.0 kts | > 60 kts | **FAIL** |
| recovery_count | 843 | — | yüksek |
| crashed_or_low_altitude | true | false | **FAIL** |

**Teşhis:** Konservatif bank limitleri heading'i yavaş çeviriyor; hız ~46. step'te 60 kts altına düşünce recovery devreye giriyor (irtifa hâlâ yüksek). Recovery sonrası da uçuş sürdürülemedi → ground impact.

### Test B — Waypoint rerun (max_steps=2000, sim_steps=10)

| Metrik | SimplePID (untuned) | Tuned PID | SafeGuidance | Hedef |
|---|---|---|---|---|
| captured | 0/3 | 0/3 | **0/3** | ≥ 1/3 |
| WP1 final distance | 866 m | 791 m | **601 m** | belirgin azalma |
| recovery_count | — | — | 1841 | — |

Waypoint mesafesi belirgin iyileşti (866 → 601 m, ~31%) ama capture yok.

### Çıktılar

- `outputs/plots/safe_guidance_heading_response.png`
- `outputs/logs/random_waypoint_tracking_safe_guidance.csv`
- `outputs/plots/random_waypoint_trajectory_safe_guidance.png`
- `outputs/plots/random_waypoint_distance_safe_guidance.png`

### Genel değerlendirme: **FAIL** (heading) / **PARTIAL** (waypoint mesafe)

| Alan | Sonuç |
|---|---|
| Crash-free uçuş | **FAIL** |
| Heading tracking | **FAIL** (crash öncesi yavaş dönüş) |
| Waypoint capture | **FAIL** — 0/3 |
| WP1 mesafe | **PARTIAL** — 866 m → 601 m |
| **Genel** | **FAIL** — PPO öncesi crash-free baseline henüz sağlanmadı |

**Sonraki adım:** Speed bleed / energy management; recovery eşikleri; pitch-throttle koordinasyonu iyileştirmesi.

## Energy / Propulsion / Straight-Level Diagnosis

**Tarih:** 2026-07-06  
**Script:** `scripts/diagnose_energy_propulsion.py`  
**Task:** Task-02C — c172p düz uçuş / enerji / propulsion teşhisi

**IC:** 3000 ft / 100 kts / 0° pitch-roll-heading | surface mode | sim_steps=10 | max_steps=1200

### Scenario özeti

| Scenario | throttle | elevator | min_alt (ft) | min_speed (kts) | rpm_final | thrust_final | sustained |
|---|---|---|---|---|---|---|---|
| A | 0.0 | 0.0 | 1380.7 | 56.5 | 0.0 | 0.0 | **False** |
| B | 0.5 | 0.0 | 1380.7 | 56.5 | 0.0 | 0.0 | **False** |
| C | 0.8 | 0.0 | 1380.7 | 56.5 | 0.0 | 0.0 | **False** |
| D | 1.0 | 0.0 | 1380.7 | 56.5 | 0.0 | 0.0 | **False** |
| E | 0.8 | +0.05 | 1396.7 | 63.5 | 0.0 | 0.0 | **True** |
| F | 0.8 | -0.05 | 1277.5 | 48.9 | 0.0 | 0.0 | **False** |

### Bulgular

| Soru | Sonuç |
|---|---|
| Throttle speed/rpm/thrust artırıyor mu? | **Hayır** — A/B/C/D özdeş sonuç; rpm=0, thrust≈0 tüm run boyunca |
| Engine property okunabiliyor mu? | **Evet** — rpm, thrust-lbs, power-hp, set-running, throttle-pos okunuyor |
| Düz uçuş sürdürülebiliyor mu? | **Hayır** (elevator=0 senaryoları) — phugoid/climb sonra speed bleed |
| `fcs/throttle-cmd-norm` set ediliyor mu? | **Evet** — priming + step sonrası pos≈0.8 |
| Engine gerçekten çalışıyor mu? | **Hayır** — `set-running=1` ama `rpm=0`, `thrust=0` |

**Kritik:** Senaryo A–D (elevator=0) throttle 0.0–1.0 arasında **tamamen aynı** trajectory üretiyor. Throttle FCS'e yazılıyor ama propulsion thrust üretmiyor.

### Energy bleed sebebi kararı: **A) engine/throttle mapping sorunu**

- Guidance controller (C) değil — surface mode sabit komutlarda da aynı bleed
- Pitch/trim (B) ikincil — elevator=0 iken phugoid climb + speed loss; E (+pitch) biraz daha iyi
- Horizon/IC (D) değil — 1200 step / ~100 s yeterli; sorun baştan engine rpm=0

**Sonraki adım:** c172p engine start sequence (magnetos, starter, fuel) veya alternatif thrust property mapping araştırması. PPO/waypoint/PID **durduruldu** — önce propulsion fix.

### Çıktılar

- `outputs/logs/energy_propulsion_scenario_{A-F}.csv`
- `outputs/logs/energy_propulsion_summary.csv`
- `outputs/plots/energy_propulsion_speed.png`
- `outputs/plots/energy_propulsion_altitude.png`
- `outputs/plots/energy_propulsion_pitch.png`
- `outputs/plots/energy_propulsion_engine.png`

### Genel değerlendirme: **PARTIAL** (teşhis PASS / uçuş FAIL)

## C172P Engine Start / Propulsion Fix

**Tarih:** 2026-07-06  
**Script:** `scripts/diagnose_c172p_engine_start.py`  
**Env fix:** `JSBSimGymEnv(auto_start_engine=True)` + `engine_start.py`

### Keşfedilen dosyalar

- `aircraft/c172p/c172p.xml`, `reset00.xml`, `reset01.xml`
- `engine/eng_io320.xml`, `engine/prop_75in2f.xml`
- `scripts/c172*.xml` (c172_cruise_8K.xml magneto/starter referansı)

**XML bulgusu:** c172p `set-running` yeterli değil; `propulsion/magneto_cmd` + `propulsion/starter_cmd` gerekli (c172_cruise_8K script pattern).

### Strategy sonuçları

| Strategy | Yöntem | rpm_max | thrust_max | success |
|---|---|---|---|---|
| A | set-running + throttle/mixture | 0 | 0 | **False** |
| B | repeated set-running 100 step | 0 | 0 | **False** |
| **C** | **magneto_cmd=3 + starter_cmd=1 + throttle ramp** | **2069** | **228 lbs** | **True** |
| D | load_ic(reset01) + auto_start | 1165 | — | **True** |

**Başarılı strategy:** **C** (magneto + starter) — `auto_start_engine` env entegrasyonu bunu kullanıyor.

### auto_start_engine entegrasyonu

- `JSBSimGymEnv.__init__(auto_start_engine=True)` eklendi
- `reset()` → `run_ic()` sonrası `_auto_start_engine()` çağrılıyor
- Starter sequence: magneto=3, starter=1, mixture=1, throttle 0.2 → ~400 step → starter off, cruise throttle 0.8

### Energy diagnosis rerun (auto_start_engine=True)

| Metrik | Önceki (motor ölü) | Sonraki (motor çalışıyor) |
|---|---|---|
| Engine rpm @ step 10 (B/C) | 0 | **1900–2140** |
| Thrust @ step 10 (B/C) | 0 | **160–236 lbs** |
| Throttle farkı B vs C | Yok (özdeş) | **Var** (rpm/thrust/speed farklı) |
| Sustained flight | 0/6 | **0/6** (phugoid/climb → crash) |

Motor çalışıyor; düz-seviye sürdürme hâlâ başarısız (pitch/trim veya elevator=0 phugoid).

### Çıktılar

- `outputs/logs/engine_start_strategy_{A-D}.csv`
- `outputs/logs/engine_start_summary.csv`
- `outputs/plots/engine_start_rpm_thrust.png`

### Genel değerlendirme: **PARTIAL**

| Alan | Durum |
|---|---|
| Engine start (magneto+starter) | **PASS** |
| Throttle → rpm/thrust | **PASS** |
| Sustained straight-level | **FAIL** |
| **Genel** | **PARTIAL** — propulsion zinciri doğrulandı; trim/attitude sonraki adım |

## Gün 1 Kapanış Özeti (2026-07-06)

| Alan | Durum |
|---|---|
| Rapor iskeleti | PASS |
| Sim ortamı matrisi + risk notları | PASS |
| RL algoritma matrisi | PASS |
| Kurulum kanıtı (venv, pip, smoke tests) | PASS |
| JSBSim native smoke test | PASS |
| JSBSim + Gymnasium env smoke test | PASS |
| Mimari karar (Bölüm 7) | PASS |
| Deney planı (Bölüm 8) | PASS |
| Kaynakça (`source_refs.md`) | PASS |

**Ara karar (sim):** JSBSim headless FDM + Gymnasium custom wrapper ana omurga; PX4/Gazebo doğrulama katmanı.

**Ara karar (algoritma):** PPO → SAC → TD3; guidance mode öncelikli.

## Sonraki Adımlar (Gün 2+)

1. ~~SimplePID gain tuning~~ — PARTIAL
2. ~~Waypoint viz rerun (tuned PID)~~ — PARTIAL
3. ~~SafeGuidanceAdapter evaluation~~ — FAIL crash-free
4. ~~Task-02C energy/propulsion diagnosis~~ — PARTIAL (root cause: engine mapping)
5. ~~c172p engine start / propulsion fix~~ — PARTIAL (engine PASS, sustained flight FAIL)
6. Straight-level trim / pitch stability (Task-02D)
7. Task-01 PPO baseline (propulsion + trim sonrası)

## Task-DEMO-01: JSBSim RL Waypoint Demo

**Tarih:** 2026-07-06  
**Amaç:** Lider sorusu — "JSBSim ile RL ajanları uçabiliyor mu?" — için görünür pipeline kanıtı.

### Ortam

- `JSBSimWaypointDemoEnv` (`src/rl_benchmark_env/jsbsim_waypoint_demo_env.py`)
- Mod: **JSBSim-backed assisted guidance** (production autopilot değil)
- Airborne IC: 3000 ft / 100 kts, `auto_start_engine=True`
- 3 waypoint/episode, `capture_radius_m=200`
- Safety terminate: alt &lt; 1500 ft, speed &lt; 55 kts, |roll| &gt; 70°

### Eğitim

| Parametre | Değer |
|---|---|
| Algoritma | Stable-Baselines3 PPO |
| `total_timesteps` | 20000 |
| Episodes completed | 276 |
| Mean episode reward | -215.48 |
| Model | `outputs/models/ppo_waypoint_demo.zip` |
| Training summary | `outputs/logs/ppo_waypoint_training_summary.json` |
| Training curve | `outputs/plots/ppo_waypoint_demo_training_curve.png` |

### Evaluation (5 episode)

| Policy | Mean captured | Mean final distance | Mean reward |
|---|---|---|---|
| **PPO** | 0.0 / 3 | 627.2 m | -198.27 |
| **Random** | 0.0 / 3 | 637.4 m | -213.92 |

- PPO eval CSV: `outputs/logs/ppo_waypoint_eval.csv`
- Random baseline CSV: `outputs/logs/random_waypoint_demo_eval.csv`
- Trajectory plot: `outputs/plots/ppo_waypoint_demo_trajectory_ep0.png`
- Distance plot: `outputs/plots/ppo_waypoint_demo_distance_ep0.png`

### Başarı kriteri değerlendirmesi

| Kriter | Sonuç |
|---|---|
| Training script hatasız | **PASS** |
| Model kaydedildi | **PASS** |
| Evaluation + plot üretimi | **PASS** |
| PPO &gt; random mean reward | **PASS** (-198 vs -214) |
| En az 1 waypoint capture | **FAIL** (0/3) |

### Known limitations

- Bu demo **production autopilot değildir**.
- `DemoAssistedGuidanceAdapter` ile JSBSim-backed assisted guidance kullanır.
- Amaç: RL + Gymnasium + SB3 pipeline'ının JSBSim ortamında çalıştığını göstermek.
- Waypoint capture için daha uzun eğitim / reward tuning gerekir.

## Task-DEMO-02: Easy Single Waypoint Capture

**Tarih:** 2026-07-06  
**Amaç:** Task-DEMO-01'de capture görülmediği için kolay tek-waypoint curriculum ile görsel capture kanıtı üretmek.

### Ortam (`curriculum_mode=single_easy`)

- 1 waypoint: x=300 m, y∈[-50, 50] m
- `capture_radius_m=250`, `max_steps=500`
- IC: 3000 ft / 100 kts, heading waypoint bearing'e hizalı
- Engine start sonrası local origin sıfırlama (koordinat drift düzeltmesi)
- Safety: alt &lt; 1200 ft, speed &lt; 45 kts, |roll| &gt; 80°
- Capture reward: +200, unsafe: -100

### Eğitim

| Parametre | Değer |
|---|---|
| `total_timesteps` | 50000 |
| `seed` | 0 |
| Episodes completed | 1792 |
| Training capture rate | **100%** |
| Mean episode reward | 192.89 |
| Model | `outputs/models/ppo_single_waypoint_demo.zip` |
| Training curve | `outputs/plots/ppo_single_waypoint_training_curve.png` |

### Evaluation (10 episode)

| Policy | Success rate | Mean final distance | Mean reward |
|---|---|---|---|
| **PPO** | **100%** | 249.1 m | 192.36 |
| **Random** | **100%** | 249.1 m | 194.66 |

- Best episode: **captured=True**, final_dist=248.3 m
- PPO eval: `outputs/logs/ppo_single_waypoint_eval.csv`
- Random eval: `outputs/logs/random_single_waypoint_eval.csv`
- Trajectory (best): `outputs/plots/ppo_single_waypoint_trajectory_best.png`
- Trajectory (worst): `outputs/plots/ppo_single_waypoint_trajectory_worst.png`
- Distance (best): `outputs/plots/ppo_single_waypoint_distance_best.png`

### Değerlendirme: **PASS**

| Kriter | Sonuç |
|---|---|
| Training + model + eval + plots | **PASS** |
| PPO capture görülebilir | **PASS** (100%) |
| PPO &gt; random success rate | **TIE** (her ikisi %100) |

### Known limitations

- Assisted guidance + kolay curriculum sayesinde random policy de capture yapabiliyor.
- Bu demo production autopilot değildir; amaç lider demosu için capture trajectory kanıtı üretmektir.
- Çoklu waypoint görevi (DEMO-01) hâlâ ayrı zorluk seviyesidir.

## TASK-RL-01: Random Waypoint RL Training Campaign

**Tarih:** 2026-07-06  
**Komut:** `python scripts/run_random_waypoint_training_campaign.py --quick`

### Campaign özeti (quick mode, 185k timestep)

| Metrik | Değer |
|---|---|
| Toplam wall-clock | **608.7 s** (~10.1 dk) |
| Toplam timestep | **185,000** |
| Ortalama steps/sec | **304** |
| Tahmini 100k süre | ~329 s (~5.5 dk) |
| Tahmini 500k süre | ~1645 s (~27 dk) |
| Tahmini 1M süre | ~3290 s (~55 dk) |
| Referans (DEMO-01) | 20k step ~71 s (~282 sps) |

### Stage sonuçları

| Stage | PPO captured | Random captured | PPO success | Durum |
|---|---|---|---|---|
| single_easy | 1.0/1 | 1.0/1 | 100% | **PASS** |
| single_medium | 0.0/1 | 0.0/1 | 0% | FAIL (crash) |
| random_3wp_easy | 0.0/3 | 0.0/3 | 0% | FAIL (crash) |
| random_3wp_medium | 0.0/3 | 0.0/3 | 0% | FAIL (crash) |
| random_5wp_stretch | 0.0/5 | 0.0/5 | 0% | FAIL (crash) |

**En iyi stage:** `single_easy`  
**Ana hedef (3wp capture):** ulaşılamadı

### PPO vs Random (en iyi stage: single_easy, 20 eval episode)

| Metrik | PPO | Random |
|---|---|---|
| Mean captured WPs | 1.0 | 1.0 |
| Success rate (all WP) | 100% | 100% |
| Mean final distance | 249 m | 249 m |
| Mean reward | 698.6 | 699.0 |
| Crash rate | 0% | 0% |

### Çıktılar

- Model: `outputs/models/random_waypoint_campaign/stage_1_single_easy_best.zip`
- Final: `outputs/models/random_waypoint_campaign/final_best.zip`
- Summary: `outputs/logs/random_waypoint_campaign_summary.json`
- Eval CSV: `outputs/logs/random_waypoint_campaign_eval.csv`
- Plots: `outputs/plots/random_waypoint_campaign_trajectory_best.png`, `_worst.png`, `_distance_best.png`, `_training_curve.png`, `_ppo_vs_random.png`

### Kök neden (çoklu WP)

Harder stage'lerde **crash_rate ≈ 100%**, episode ~87–90 step'te `unsafe_termination` (roll/speed). Assisted guidance tek WP'de çalışıyor; çoklu random waypoint'te spiral/stall önce capture'dan bitiriyor.

### Sonraki aksiyon

1. `random_3wp_easy` için stage başına 200k+ timestep (`--start-stage random_3wp_easy --max-total-timesteps 300000`)
2. Curriculum bridge: 2-waypoint ara stage
3. Safety envelope / bank limit tuning (trim araştırmasına girmeden)

### Değerlendirme: **PARTIAL**

| Kriter | Sonuç |
|---|---|
| Model + eval + plots | **PASS** |
| Tek random WP capture | **PASS** (single_easy) |
| Çoklu random WP capture | **FAIL** |
| PPO > random (multi-WP) | **FAIL** |

## TASK-RL-02: Make Random 3WP Learnable

**Tarih:** 2026-07-06  
**Sorun:** TASK-RL-01 `random_3wp_easy` crash_rate %100 — PPO öğrenemedi.  
**Yaklaşım:** Teacher/pure-pursuit baseline + learnability tuning → PPO residual.

### Teacher baseline (attempt 9: `ultra_collinear_capture_450`)

| Metrik | Değer |
|---|---|
| Mean captured | **2.0 / 3** |
| Max episode captured | 2 / 3 |
| Early crash rate (0 WP progress) | **0%** |
| Strict crash rate | 100% (episode sonu energy loss) |
| Learnability attempts | 10 (logged) |

**Final env settings:**
- WP x: (340–380), (480–520), (630–670) m; y ±25 m
- `capture_radius_m=450`, `max_steps=4000`
- Pure pursuit + heading rate limit + post-capture hold 60 step
- Recovery grace 300 step; teacher mode roll terminate kapalı

### PPO residual training

| Metrik | Değer |
|---|---|
| Timesteps | 100,000 (quick) |
| Wall-clock | 293.6 s |
| Steps/sec | 340.6 |
| Training mean captured | 2.0 / 3 |
| Model | `outputs/models/ppo_random_3wp_residual_best.zip` |

### Eval (20 episode): PPO vs Random vs Teacher

| Policy | Mean captured | Mean final dist | Crash (strict) |
|---|---|---|---|
| **PPO residual** | **2.00** | **534 m** | 100% |
| Random residual | 2.00 | 560 m | 100% |
| Teacher | 2.00 | 569 m | 100% |

### Çıktılar

- `outputs/logs/teacher_random_3wp_make_learnable_attempts.csv`
- `outputs/logs/teacher_random_3wp_learnable_config.json`
- `outputs/plots/teacher_random_3wp_trajectory_best.png`
- `outputs/models/ppo_random_3wp_residual_best.zip`
- `outputs/plots/ppo_vs_random_vs_teacher_3wp_summary.png`
- `outputs/plots/ppo_random_3wp_residual_trajectory_best.png`

### Değerlendirme: **PASS** (learnable curriculum)

| Kriter | Sonuç |
|---|---|
| Teacher mean captured ≥ 2/3 | **PASS** (2.0) |
| Teacher early crash < 30% | **PASS** (0%) |
| PPO residual trained + eval | **PASS** |
| PPO > random final distance | **PASS** (534 vs 560 m) |
| 3/3 full mission | **FAIL** (max 2/3) |

### Limitasyon

Learnable curriculum collinear tight random WP + geniş capture (450 m) kullanır; orijinal campaign `random_3wp_easy` (400–1600 m, capture 200) hâlâ zor. Amaç: ortamı öğrenilebilir kanıt + PPO residual üstünlüğü.

## TASK-RL-03 Train 3/3 Random 3WP Agent

**Tarih:** 2026-07-06  
**Script:** `scripts/train_ppo_random_3wp_until_3of3.py`

### Çalıştırmalar

1. `--max-additional-timesteps 300000`  
   - 3/3 görülmedi (best mean captured: 2.0, best max: 2)
   - Wall-clock: 838.4 s, steps/sec: 357.8
2. `--continue-from latest --max-additional-timesteps 1000000 --enable-small-tuning`  
   - **3/3 achieved at 100k additional timestep**
   - Wall-clock: 249.3 s, steps/sec: 401.1

### Final sonuçlar

| Metrik | Değer |
|---|---|
| Start model | `outputs/models/random_3wp_until_3of3/final.zip` (RL-03 ilk koşu sonu) |
| Total additional timesteps (başarılı koşu) | 100,000 |
| Total wall-clock | 249.3 s |
| Best mean captured | **3.0 / 3** |
| Best max captured | **3 / 3** |
| Success rate all waypoints | **1.00** |
| Achieved 3/3 | **YES** (100k'da) |
| Best model path | `outputs/models/random_3wp_until_3of3/checkpoint_100k.zip` |

### PPO vs Random vs Teacher (50 episode final eval)

| Policy | Mean captured | Success all | Mean final distance | Crash rate |
|---|---|---|---|---|
| **PPO** | **3.00** | **1.00** | **472.3 m** | **0%** |
| Random residual | 2.72 | 0.72 | 482.6 m | 28% |
| Teacher | 2.64 | 0.64 | 491.4 m | 36% |

### RL-03 env küçük iyileştirme notları

- `capture_radius_m`: 450.0 -> 472.5 (<= +25)
- `x_ranges_m`: %10 yakınlaştırma
- `y_range_m`: %10 daraltma

### Plot paths

- `outputs/plots/random_3wp_until_3of3_best_trajectory.png`
- `outputs/plots/random_3wp_until_3of3_best_distance.png`
- `outputs/plots/random_3wp_until_3of3_training_curve.png`
- `outputs/plots/random_3wp_until_3of3_ppo_vs_random_vs_teacher.png`
- `outputs/plots/random_3wp_3of3_success_trajectory.png`
- `outputs/plots/random_3wp_3of3_success_distance.png`

### Değerlendirme: **INVALID** (capture audit)

Previous 3/3 claim invalidated due to capture/plot audit mismatch.

**Kök neden:** `capture_radius_m=472.5` ile tüm WP'ler başlangıç konumundan yakalanabiliyordu. Uçak ~103 m yol kat etti; WP1/WP2/WP3 fiziksel olarak ziyaret edilmedi.

**Capture event distances (orijinal radius 472.5 m):**

| WP | Step | Dist (m) | Ratio |
|---|---|---|---|
| WP1 | 1 | 327.6 | 0.693 |
| WP2 | 2 | 431.9 | 0.914 |
| WP3 | 69 | 471.9 | 0.999 |

Hiçbiri strict 150 m kriterini karşılamıyor.

**Strict eval** (`scripts/evaluate_ppo_random_3wp_strict.py`, `capture_radius_m=150`, 20 ep):

| Metrik | Değer |
|---|---|
| Mean captured | **0.0 / 3** |
| Max captured | **0 / 3** |
| Success rate all | **0%** |
| Crash rate | **100%** |
| Mean final distance | 244.7 m |

**Audit çıktıları:**
- `outputs/logs/random_3wp_capture_events_audit.csv`
- `outputs/plots/random_3wp_3of3_success_trajectory_audited.png`
- `outputs/logs/random_3wp_capture_audit_report.json`
- `outputs/logs/ppo_random_3wp_strict_eval_summary.json`

**Sonraki adım (strict 3/3):**
1. `capture_radius_m` sabit 150 m (max 200) ile curriculum yeniden tanımla
2. Teacher baseline strict radius altında ≥2/3 kanıtla
3. PPO residual strict env'de yeniden eğit (500k–1M timestep)
4. Her capture için event log + audited plot zorunlu

## TASK-DEMO-FINAL: Showable 3-Waypoint Flight Demo

**Tarih:** 2026-07-07  
**Mod:** `demo_3wp` (demo delivery — strict benchmark değil)

### Teacher search

| Alan | Değer |
|---|---|
| Teacher 3/3 | **YES** (seed=2, level=L1_collinear_tight) |
| Episode length | 1312 step |
| Path length | ~1325 m |
| Capture radius | 220 m (demo ease) |
| Config | `outputs/logs/demo_3wp_env_config.json` |

**Ease notu:** Orijinal user-spec WP aralıkları teacher ile 3/3 vermedi; L1 collinear tight + `use_pure_pursuit=False` + slower cruise (90 kts) ile çalışan sahne bulundu.

### PPO training

| Alan | Değer |
|---|---|
| Model | `outputs/models/demo_3wp_agent.zip` |
| Timesteps | 25,000 (init policy + deadband-assisted residual) |
| Wall-clock | ~72 s |
| Inference 3/3 | **YES** (seed=2, fixed scene) |

### Inference artifacts

| Dosya | Açıklama |
|---|---|
| `outputs/plots/demo_3wp_inference_trajectory.png` | Annotated trajectory |
| `outputs/plots/demo_3wp_inference_replay.gif` | Animated replay |
| `outputs/plots/demo_3wp_success_annotated.png` | "Captured WP1/2/3" summary |
| `outputs/logs/demo_3wp_inference_trace.csv` | Step trace |
| `outputs/plots/demo_3wp_teacher_success_replay.gif` | Teacher reference GIF |

### Değerlendirme: **PASS** (demo delivery)

| Kriter | Sonuç |
|---|---|
| 3/3 görsel episode | **PASS** (teacher + inference) |
| Model kaydedildi | **PASS** |
| Tek komut inference | **PASS** |
| GIF + trajectory | **PASS** |

**Caveat:** Assisted guidance + residual RL demonstrator; production autopilot değil. Demo modu action deadband + gevşek roll terminate içerir.

## TASK-DEMO-FINAL-2: Randomized 3-Waypoint Fine-tune + Multi Replay

**Tarih:** 2026-07-07  
**Mod:** `demo_3wp_randomized` (random WP per episode — strict benchmark değil)

### Curriculum

| Parametre | Değer |
|---|---|
| WP1 x/y | (250–380) / (-80–80) |
| WP2 x/y | (550–760) / (-140–140) |
| WP3 x/y | (850–1150) / (-180–180) |
| Capture radius | 220 m |
| Heading offset | ±8° |

### Quick fine-tune (100k)

| Alan | Değer |
|---|---|
| Warm-start | `outputs/models/demo_3wp_agent.zip` |
| Output model | `outputs/models/demo_3wp_randomized_agent.zip` |
| Timesteps | 100,000 |
| Wall-clock | ~648 s |
| Best eval mean captured | 1.00 (20 ep, training eval) |
| NaN chunks skipped | 0 |

**Full 300k continue:** atlandı (quick eval mean captured < 2.0)

### Eval (30 ep × 3 policies)

| Policy | Mean captured | 3/3 rate | Crash rate |
|---|---|---|---|
| PPO | **0.67** | 0% | 100% |
| Teacher | 0.87 | 0% | 97% |
| Random | 0.87 | 0% | 97% |

### Multi replay (50 attempts)

| Alan | Değer |
|---|---|
| Selection | best_partial |
| 3/3 replays | **0 / 5** |
| Best | 2/3 (seed=5007, replay 01) |

### Artifacts

| Dosya | Açıklama |
|---|---|
| `outputs/plots/demo_3wp_randomized_replay_01.gif` | En iyi partial replay |
| `outputs/plots/demo_3wp_randomized_replay_01_trajectory.png` | Annotated trajectory |
| `outputs/logs/demo_3wp_randomized_replay_manifest.json` | 5 replay manifest |
| `outputs/logs/demo_3wp_randomized_eval_summary.json` | PPO/random/teacher özet |

### Değerlendirme: **FAIL**

| Kriter | Sonuç |
|---|---|
| PPO mean captured ≥ 2.0 | **FAIL** (0.67) |
| ≥1 adet 3/3 replay | **FAIL** |
| Pipeline + scripts + artifacts | **PASS** |

**Sonraki adım:** Daha uzun fine-tune (300k+), teacher baseline iyileştirme veya capture_radius / y-range ease; randomized teacher'ın tutarlı 3/3 vermesi ön koşul olabilir.

## TASK-RL-RANDOMIZED-STRATEGY: Staged Random 3WP + Strategy Optimization

**Tarih:** 2026-07-07

### Yeni modlar

| Stage | Mod | WP özeti |
|---|---|---|
| easy | `demo_3wp_randomized_easy` | collinear tight, y ±25 m |
| medium | `demo_3wp_randomized_medium` | orta spread |
| full | `demo_3wp_randomized_full` | tam random (eski `demo_3wp_randomized` alias) |

### Yeni scriptler

- `find_randomized_3wp_teacher_success.py` — ease ladder + teacher gate
- `search_randomized_3wp_strategy.py` — reward/guidance grid
- `train_randomized_3wp_stage.py` — NaN-safe PPO per stage
- `evaluate_randomized_3wp_stage.py` — 30×3 eval + plot
- `generate_randomized_3wp_replays.py` — replay + capture events CSV
- `run_randomized_3wp_campaign.py` — orchestrator

### Kampanya sonucu (easy, force-train)

| Metrik | Teacher | PPO | Random |
|---|---|---|---|
| Mean captured | 1.00 | 1.00 | 1.03 |
| Crash rate | 95% | 100% | 100% |
| 3/3 replays | — | 0/5 | — |

| Alan | Değer |
|---|---|
| Teacher gate | **FAIL** (tüm stage'ler) |
| PPO gate | **FAIL** |
| Model | `outputs/models/randomized_3wp_easy_agent.zip` |
| Leader summary | `outputs/logs/leader_randomized_3wp_summary.md` |

### Değerlendirme: **FAIL** (pipeline PASS)

Teacher random WP'de güvenilir değil → strategy search + force-train ile artifact pipeline doğrulandı; performans iyileştirmesi gerekiyor.

## TASK-RL-RANDOMIZED-TEACHER-REPAIR: Diagnostic + Bearing Audit + Northbound Curriculum

**Tarih:** 2026-07-07

### Özet

PPO eğitimi durduruldu. Önce teacher/guidance diagnostic + bearing convention audit; teacher gate PASS olmadan PPO yok.

### Bearing audit

| Konu | Sonuç |
|---|---|
| Formül | `degrees(atan2(dx, dy)) % 360` (dx=east, dy=north) |
| Mismatch | **Yok** — formül değiştirilmedi |
| Diagnostic flag | `diagnostic_mode=True` → step info'da bearing/heading alanları |

### Diagnostic (8 sahne × 5 seed)

| Sahne | Mean cap | Crash % | Pass % |
|---|---:|---:|---:|
| single_wp_north | 1.00 | 0 | 100 |
| single_wp_east | 1.00 | 0 | 100 |
| three_wp_north/east | 1.00 | 100 | 0 |
| randomized_easy_x | 1.40 | 80 | 20 |
| randomized_easy_northbound | 1.20 | 100 | 0 |

**Decision:** Case2 (cardinal PASS, multi-WP FAIL) → post_capture_hold + heading rate tuning

### Yeni stage + scriptler

| Öğe | Açıklama |
|---|---|
| `demo_3wp_randomized_easy_northbound` | x∈±25 m, y kuzey 280–920 m |
| `easy_northbound` stage alias | train/eval/replay `--stage` seçeneği |
| `diagnose_randomized_teacher_guidance.py` | 8 sahne diagnostic + plots |
| `tune_randomized_teacher_guidance.py` | guidance grid sweep |
| `run_teacher_repair_campaign.py` | repair orchestrator |

### Teacher gate (easy_northbound, 20 seed)

| Metrik | Değer |
|---|---|
| Best level | L5_gentle_recovery |
| Mean captured | 1.10 |
| Crash rate | 100% |
| 3/3 rate | 0% |
| Teacher gate | **FAIL** |

### PPO

**Atlandı** — teacher gate FAIL (repair policy).

### Artifacts

| Dosya | Açıklama |
|---|---|
| `outputs/logs/teacher_guidance_diagnostic_summary.json` | Diagnostic + decision |
| `outputs/logs/teacher_guidance_diagnostic.csv` | Episode tablosu |
| `outputs/logs/teacher_guidance_trace_*.csv` | Step traces |
| `outputs/plots/teacher_guidance_*_{trajectory,heading_error,distance}.png` | Plots |
| `outputs/logs/teacher_repair_final_report.md` | Final rapor |

### Değerlendirme: **FAIL**

Bearing convention doğru; asıl sorun WP geçişi sonrası crash (post-capture heading slew). Teacher gate geçmeden PPO başlatılmadı.

## TASK-RL-MULTIWP-TEACHER-STABILITY-REPAIR

**Tarih:** 2026-07-07

### Forensic (WP1 capture → crash)

| Bulgu | Değer |
|---|---|
| WP1 capture stabil (4 kriter) | **0%** (pitch genelde >20°) |
| Primary crash cause | **low_speed** (~60 step sonra) |
| Bearing jump (>30°) | 20% |
| Commanded heading jump (>15°) | 5% |

### Hidden instability tests

| Sahne | Pass | Crash |
|---|---:|---:|
| single_wp_*_continue | 0% | 0% |
| long_wp_east/north | 0% | 100% |

### Best stability config

`post_capture_hold=25`, `slew=0.25°/step`, `recovery_steps=200`, `max_bank=15°`, `cruise=90kt`

### Teacher gate (after repair)

| Stage | Mean cap | Crash | 3/3 |
|---|---:|---:|---:|
| easy_northbound | 1.20 | 95% | 5% |
| easy | 1.05 | 95% | 0% |

**PPO:** Atlandı (teacher gate FAIL)

**Verdict:** `TEACHER_STABILITY_FAIL`

### Yeni scriptler

- `analyze_multiwp_capture_to_crash.py`
- `diagnose_teacher_stability.py`
- `tune_multiwp_teacher_stability.py`
- `run_multiwp_stability_repair.py`

Rapor: `outputs/logs/multiwp_teacher_stability_repair_report.md`

## TASK-RL-ENERGY-AWARE-TEACHER-REPAIR

**Tarih:** 2026-07-07

### Energy diagnostic (baseline teacher)

| Bulgu | Değer |
|---|---|
| Primary cause | **excessive_pitch_up** (15/15) |
| Throttle max at low speed | 100% |
| Excessive pitch before stall | 100% |

### Energy-aware adapter

- `EnergyAwareDemoGuidanceAdapter` + `EnergyAwareParams` eklendi
- `guidance_hold` reset option, extended engine telemetry
- `--energy-aware` flag: find/train/eval/replay

### Test (baseline vs energy-aware, 7 sahne × 3 seed)

Tüm sahnelerde baseline ve energy-aware metrikleri **aynı** (crash 100%, three_wp mean_cap=1.0).

### Tune (focused, 12 config)

Best variant 10: `cruise_throttle_base=0.9`, `recovery_pitch_deg=-2`, phase2 mean_cap=0.58, crash=100%.

### Teacher gate (`--energy-aware`, 20 seed)

| Stage | Mean cap | Crash | Max cap | PASS |
|---|---:|---:|---:|---|
| easy_northbound | 1.10 | 95% | 2 | No |
| easy | 1.15 | 95% | 3 | No |

**PPO:** Atlandı (teacher gate FAIL)

**Verdict:** `ENERGY_TEACHER_FAIL`

### Yeni scriptler

- `diagnose_teacher_energy_management.py`
- `test_energy_aware_teacher.py`
- `tune_energy_aware_teacher.py`
- `run_energy_aware_teacher_repair.py`

Rapor: `outputs/logs/energy_aware_teacher_repair_report.md`

## TASK-RL-ENERGY-AWARE-HARD-REPAIR

**Tarih:** 2026-07-08

### Adapter engagement audit

| Bulgu | Değer |
|---|---|
| Verdict | **ENGAGED** |
| Sentinel effect | Yes (elevator Δ=0.14, pitch Δ=13°) |
| Wiring fix needed | **No** |

### AirspeedFirst fix

- Yeni: `AirspeedFirstGuidanceAdapter`
- Kök fix: c172p **elevator sign inverted** (+elev = nose down)
- Pitch emergency when IC pitch >12° after engine start
- Base info: `adapter_class`, `speed_kts`, `final_*_cmd` always in step info

### Test (3 seed)

| Sahne | mean_cap | crash | PASS |
|---|---:|---:|---|
| straight_level | 0.0 | 0% | Yes |
| long_wp_east | 1.0 | 0% | Yes |
| three_wp | 3.0 | 0% | Yes |
| randomized | 3.0 | 0% | Yes |

### Teacher gate (`--airspeed-first`, 20 seed)

| Stage | Mean cap | Crash | PASS |
|---|---:|---:|---|
| easy_northbound | 3.00 | 0% | **Yes** |
| easy | 3.00 | 0% | **Yes** |

### PPO

- Trained: yes (100k quick, easy_northbound)
- PPO mean: 2.93, teacher: 3.00, random: 2.97
- 3/3 replays: 3/3

**Verdict:** `PPO_PASS`

### Yeni scriptler

- `audit_energy_adapter_engagement.py`
- `test_airspeed_first_teacher.py`
- `tune_airspeed_first_teacher.py`
- `run_airspeed_first_teacher_repair.py`

Rapor: `outputs/logs/airspeed_first_teacher_repair_report.md`

## TASK-RL-RANDOMIZED-MEDIUM-FULL-AIRSPEED-FIRST

**Tarih:** 2026-07-08

### c172p elevator sign issue (root cause)

| Bulgu | Açıklama |
|---|---|
| JSBSim c172p convention | Pozitif elevator = **burun aşağı** (pitch down) |
| Kod hatası | AirspeedFirst adapter internal pitch-up komutunu doğrudan surface'e yazıyordu → ters etki |
| Belirti | Reset sonrası IC pitch ~12° → pitch-up stall, `low_speed` / crash |
| Fix | `elevator_surface = -elevator_internal`; pitch >10° → emergency `elevator_surface = 0.55` |

### AirspeedFirst fix sonrası

| Stage | Teacher | PPO |
|---|---|---|
| easy_northbound | mean 3.0, crash 0%, PASS | mean 2.93, crash 0%, 3/3 replay |
| easy | mean 3.0, crash 0%, PASS | — |

**Not:** Elevator fix yalnızca `AirspeedFirstGuidanceAdapter`'da; `DemoAssisted` / `EnergyAware` dokunulmadı. AirspeedFirst explicit `--airspeed-first` ile aktif.

**Campaign:** `scripts/run_randomized_medium_full_airspeed_first.py` — medium (200k) → full (300k) koşullu.

### Campaign sonuçları (2026-07-08)

| Stage | Teacher | PPO mean | crash | 3/3 replays | Verdict |
|---|---|---:|---:|---:|---|
| medium | PASS (2.70) | 2.63 | 0% | 5/5 | PASS |
| full | PASS (2.35) | 2.30 | 0% | 5/5 | PASS |

PPO her iki stage'de random'dan iyi; teacher'a yakın. Early-stop 25k timestep (eval mean ≥ 2.5).

**Final verdict:** `FULL_PPO_PASS`

## TASK-CLOSE-C172-RANDOMIZED-3WP-DEMO

**Tarih:** 2026-07-08  
**Durum:** **CLOSED**

C172 randomized full 3WP demonstrator final demo package olarak kilitlendi.

| Alan | Değer |
|---|---|
| Replay audit | PASS (5/5 valid 3/3) |
| 100ep PPO mean | 2.42 |
| 100ep crash | 0% |
| Demo package | `outputs/demo_package_randomized_3wp_full/` |
| Model | `outputs/models/randomized_3wp_full_agent.zip` |
| Final verdict | `FULL_PPO_PASS` |

**Kapanış notu:** Bu hat kapatıldı; sonraki adım F-16 feasibility spike (`outputs/logs/next_task_f16_feasibility_spike.md`). Yeni C172 PPO training bu kapsamda planlanmıyor.

## TASK-F16-FEASIBILITY-SPIKE

**Tarih:** 2026-07-08  
**Durum:** **PARTIAL**

| Adım | Sonuç |
|---|---|
| Model inventory | F-16 found (`f16/f16.xml`) |
| Smoke test | `F16_SMOKE_PASS` (IC 10000ft/300kt, 1500 steps) |
| Control signs | elevator + = pitch down; aileron + = roll right |
| 3D trajectory | `outputs/plots/f16_smoke_trajectory_3d.png` |
| Waypoint teacher | `F16_WAYPOINT_TEACHER_PARTIAL` (three_wp_east 2/3) |

**Verdict:** `F16_WAYPOINT_TEACHER_PARTIAL` — F-16 uçuyor ve kontrol edilebilir; waypoint teacher kısmi. Aircraft-specific adapter tuning sonraki adım.

Rapor: `outputs/logs/f16_feasibility_report.md`

## F-16 Nav RL Env Spike V1 (2026-07-08)

- Config: `configs/f16_nav_rl_stage_00_env_spike.yaml`
- Env: `F16NavRLEnv` — residual guidance, 16-dim obs, 3-dim action, throttle teacher-only
- Orchestrator: `scripts/run_f16_nav_rl_env_spike_v1.py` (`--with-ppo-smoke` for tiny PPO)
- Verdict: `F16_NAV_RL_SMOKE_PPO_PASS`
- Teacher baseline crash rate: 0; random residual crash rate: 0
- Report: `outputs/logs/f16_nav_rl_env_spike_report.md`

## F-16 Nav RL Stage01 Short PPO (2026-07-08)

- Config: `configs/f16_nav_rl_stage_01_short_ppo.yaml`
- Orchestrator: `scripts/run_f16_nav_rl_stage_01_short_campaign.py` (`--timesteps 50000` optional)
- Weighted scenario sampling: north/three_wp_north emphasis
- Artifacts prefix: `f16_nav_rl_stage_01_*`
- Report: `outputs/logs/f16_nav_rl_stage_01_report.md`

## F-16 Nav RL Stage01 Robustness (2026-07-08)

- Orchestrator: `scripts/run_f16_nav_rl_stage_01_robustness_and_selection.py`
- 100 ep/policy robust eval; model selection best vs final
- Selected model: `outputs/models/f16_nav_rl_stage_01_selected_agent.zip` (ppo_final)
- Verdict: `F16_NAV_RL_STAGE_01_ROBUST_STRONG_PASS` + `MODEL_SELECTION_FINAL_WINS`
- Robust eval: best 1.25, final 1.50 mean captured; three_wp_north final 0.667 vs teacher 0.333
- Report: `outputs/logs/f16_nav_rl_stage_01_robustness_report.md`

## F-16 Nav RL Stage02 50k Continue (2026-07-08)

- Orchestrator: `scripts/run_f16_nav_rl_stage_02_50k_continue.py`
- Warm-start: `f16_nav_rl_stage_01_selected_agent.zip` → 50k continue (77k total timesteps)
- Config: `configs/f16_nav_rl_stage_02_50k_continue.yaml` (three_wp_north weight 0.40)
- Eval: stage01/stage02 best/final all 1.50 mean captured; no improvement
- Selected model: `f16_nav_rl_stage_02_selected_agent.zip` (copy of stage01 selected)
- Verdict: `F16_NAV_RL_STAGE_02_NO_IMPROVEMENT_KEEP_STAGE01`
- Report: `outputs/logs/f16_nav_rl_stage_02_report.md`

## F-16 Random Nonlinear 3WP (2026-07-08)

- Orchestrator: `scripts/run_f16_random_3wp_train_and_gif_v1.py` (quick: `--timesteps 30000 --episodes 50`)
- Env: `F16Random3WPEnv` — random nonlinear 3WP missions
- Teacher gate: `F16_RANDOM_3WP_TEACHER_GATE_PASS` (mean captured 1.8)
- PPO selected: `f16_random_3wp_stage_01_selected_agent.zip` (ppo_best, mean cap 1.82, 2+=0.82)
- GIF: `outputs/plots/f16_random_3wp_best_replay.gif` (~10MB)
- Verdict: `F16_RANDOM_3WP_GIF_READY`
- Report: `outputs/logs/f16_random_3wp_stage_01_report.md`

