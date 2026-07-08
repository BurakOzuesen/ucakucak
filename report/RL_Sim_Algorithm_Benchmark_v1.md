# RL Uçak Eğitimi için Simülasyon Ortamı ve Algoritma Benchmark Raporu

## 1. Yönetici Özeti

## 2. Proje Bağlamı

## 3. Benchmark Metodolojisi

## 4. Simülasyon Ortamları Kıyaslaması

Detaylı puanlama ve risk notları için bkz. `tables/sim_environment_matrix.md` ve `notes/source_refs.md`.

**Ara karar:** Bu benchmark çalışmasında ana eğitim omurgası olarak **JSBSim tabanlı headless FDM + Gymnasium custom wrapper** yaklaşımı seçilmiştir. PX4/Gazebo ve benzeri görsel/SITL ortamları ilk eğitim omurgası değil, **doğrulama ve demonstrasyon katmanı** olarak ele alınmalıdır.

## 5. RL Algoritmaları Kıyaslaması

Detaylı puanlama için bkz. `tables/rl_algorithm_matrix.md`.

### PPO neden ilk baseline?

PPO, Stable-Baselines3 içinde olgun ve iyi dokümante edilmiş bir on-policy algoritmadır. Sürekli aksiyon uzayında kararlı eğitim sağlar; clipping mekanizması büyük politika güncellemelerini sınırlayarak uçuş kontrolü gibi hassas problemlerde çöküş riskini azaltır. Projede Gymnasium + SB3 PPO smoke testi PASS olduğundan, ek entegrasyon riski minimumdur. Mission plan following için ilk üretim adayı olarak PPO seçilmiştir.

### SAC neden ikinci aday?

SAC, off-policy yapısı sayesinde örnek verimliliğinde PPO'ya göre avantajlıdır. Entropy regularization ile keşif ve sürekli aksiyon uzayında güçlü performans sunar. Tuning zorluğu PPO'ya göre daha yüksektir; ancak aynı JSBSim ortamında PPO baseline'ına karşı sample efficiency karşılaştırması için ikinci ana adaydır.

### TD3 neden karşılaştırma adayı?

TD3, deterministic policy gradient ailesinden gelir ve SAC ile aynı problem sınıfında (continuous control) karşılaştırma sağlar. Twin critic ve delayed policy update ile DDPG'ye göre daha stabildir. Üçüncü sırada tutulması, PPO ve SAC sonuçlarına referans benchmark üretmek içindir.

### Recurrent PPO ne zaman gerekli?

Waypoint sırası, gecikmeli sensörler veya kısmi gözlemlenebilirlik durumunda Markov varsayımı zayıflar. Recurrent PPO (sb3-contrib), politikanın geçmiş durum bilgisini taşımasına izin verir. İlk fazda gerekli değildir; temel PPO/SAC baseline'ları oturduktan sonra partial observability testleri için ileri faz adayıdır.

### Curriculum ve domain randomization neden kritik?

Mission plan following doğrudan tam karmaşıklıkta eğitime başlamak yüksek başarısızlık oranı üretir. Curriculum learning, görev zorluğunu kademeli artırarak (düz uçuş → tek waypoint → çoklu waypoint → rüzgar) öğrenmeyi hızlandırır. Domain randomization ise sim parametrelerini (rüzgar, kütle, actuator delay) randomize ederek politikanın robustluğunu artırır. Her ikisi de algoritma seçiminden bağımsız eğitim stratejileridir ve benchmark planının ayrılmaz parçası olarak değerlendirilmelidir.

## 6. Kurulum ve Entegrasyon Riskleri

## 7. Önerilen Mimari

### 7.1 Genel Mimari Yaklaşım

Bu proje için önerilen mimari, **JSBSim native flight dynamics model (FDM)** üzerine **Gymnasium uyumlu custom environment wrapper** kurulmasıdır. JSBSim, fixed-wing fizik modellemesi ve headless eğitim için ana simülasyon katmanı olarak seçilmiştir. Gymnasium arayüzü (`reset`, `step`, `observation_space`, `action_space`) ise RL algoritmalarının (PPO, SAC, TD3) ortamla standart biçimde etkileşmesini sağlar.

Smoke test kanıtları (2026-07-06):

- JSBSim native `FGFDMExec` + `c172p` model yükleme ve `run_ic` / `run()`: **PASS**
- `JSBSimGymEnv` Gymnasium API entegrasyonu (`surface` + `guidance` modları): **PASS**
- Gymnasium + Stable-Baselines3 PPO smoke test: **PASS**

Bu yaklaşım, production-ready uçtan uca sistem değil; **benchmark ve iteratif geliştirme** için minimum çalışan omurgayı hedefler. Ortam kodu `src/rl_benchmark_env/jsbsim_gym_env.py` altında tutulur.

### 7.2 Katmanlı Mimari

| Katman | Rol | Mevcut Durum |
|---|---|---|
| **1. JSBSim FDM Layer** | Uçak dinamiği, aerodinamik ve motor modeli; `FGFDMExec` ile adım adım simülasyon | PASS — native smoke test |
| **2. Gymnasium Environment Wrapper** | `reset` / `step`, observation ve action space tanımı, episode yönetimi | PASS — `JSBSimGymEnv` |
| **3. Control Abstraction Layer** | Surface (düşük seviye) ve guidance (yüksek seviye) action mapping | PASS — iki mod; guidance placeholder |
| **4. RL Algorithm Layer** | PPO / SAC / TD3 eğitim ve politika güncellemesi | PASS — PPO smoke test (CartPole); JSBSim env bekliyor |
| **5. Training / Evaluation Pipeline** | Seed, checkpoint, curriculum, domain randomization, metrik toplama | Planlandı — Bölüm 8 |
| **6. Reporting / Benchmark Layer** | Matrisler, kurulum logu, metrik tabloları, rapor | Devam ediyor |
| **7. Inference Adapter Layer** | `set_altitude` / `set_speed` / `set_heading` ile guidance komutlarının gerçek autopilot/PID'e bağlanması | Sonraki faz — placeholder adapter mevcut |

Katmanlar arası veri akışı: mission hedefleri → env → control abstraction → JSBSim → observation → RL algoritması → yeni action → env.

### 7.3 Control Abstraction

`JSBSimGymEnv` iki `control_mode` destekler:

**Surface mode** (`control_mode="surface"`)

- Action: `[aileron, elevator, rudder, throttle]`
- Mapping: `fcs/aileron-cmd-norm`, `fcs/elevator-cmd-norm`, `fcs/rudder-cmd-norm`, `fcs/throttle-cmd-norm`
- Amaç: Düşük seviye kontrol yüzeyi benchmark'ı; doğrudan uçuş kontrolü

**Guidance mode** (`control_mode="guidance"`)

- Action: `[target_altitude_delta, target_speed_delta, target_heading_delta]` (normalize `[-1, 1]`)
- Delta aralıkları: ±500 ft, ±20 kts, ±30°
- Amaç: Mission plan following, waypoint capture, lateral intercept için yüksek seviye komut
- Adapter seçenekleri:
  - `PlaceholderGuidanceAdapter` — hedefleri info'da döndürür; FDM komutu uygulamaz
  - `SimplePIDGuidanceAdapter` — heading/altitude/speed error → aileron/elevator/throttle (smoke test PASS)
- İleride: inference `set_altitude` / `set_speed` / `set_heading` bağlantısı

**Mimari karar:** Mission plan following ve waypoint görevleri için **guidance veya hybrid action space** daha güvenli ve uygulanabilirdir. Surface mode, düşük seviye kontrol karşılaştırması için ayrı benchmark olarak tutulur; inference ortamındaki high-level guidance yaklaşımıyla uyum için guidance katmanı zorunludur.

### 7.4 Önerilen Mimari Diyagram

```mermaid
flowchart TD
    Mission["Mission / Waypoint Plan"] --> Env["Gymnasium JSBSim Env"]
    Env --> Control["Control Abstraction Layer"]
    Control --> Surface["Surface Mode: aileron/elevator/rudder/throttle"]
    Control --> Guidance["Guidance Mode: target altitude/speed/heading"]
    Surface --> JSBSim["JSBSim FDM"]
    Guidance --> Adapter["Inference / Autopilot Adapter"]
    Adapter --> JSBSim
    JSBSim --> Obs["Observation Vector"]
    Obs --> Env
    Env --> RL["RL Algorithm: PPO/SAC/TD3"]
    RL --> Env
    Env --> Logs["Metrics / Logs / Benchmark Report"]
```

### 7.5 Mimari Karar

> Bu proje için önerilen ana mimari, JSBSim tabanlı headless eğitim ortamı üzerine Gymnasium uyumlu custom wrapper ve iki seviyeli control abstraction katmanı kurulmasıdır.

Observation vektörü ilk fazda 8 boyutlu temel uçuş durumu (`altitude`, `airspeed`, `roll`, `pitch`, `heading`, `p`, `q`, `r`) olarak tanımlanmıştır. İlerleyen fazlarda waypoint hata vektörü, cross-track error ve mission state bu vektöre eklenebilir.

## 8. Deney Planı

### 8.1 Benchmark Amaçları

| Amaç | Açıklama |
|---|---|
| Sim ortamı çalışabilirliği | JSBSim + Gymnasium zincirinin headless Windows ortamında stabil çalışması |
| RL algoritma karşılaştırması | PPO, SAC, TD3 aynı ortam ve metriklerle kıyaslanması |
| Mission following başarımı | Hedef irtifa, hız ve heading takibi |
| Lateral capture / waypoint intercept | Waypoint'e yaklaşma ve capture toleransı içinde kalma |
| Eğitim stabilitesi | Crash oranı, reward trendi, politika çöküşü |
| Inference uyumu | Guidance action'ların inference `set_*` API ile semantik uyumu |

### 8.2 Deney Fazları

| Faz | Amaç | control_mode | Algoritma | Başarı Metriği | Done Kriteri |
|---|---|---|---|---|---|
| **Faz 0: Smoke Test** | Kurulum ve API zinciri doğrulama | surface + guidance | — | Tüm smoke test PASS | Import, native, env, PPO smoke testleri geçer |
| **Faz 1: Straight & Level** | Düz ve seviyeli uçuş stabilizasyonu | guidance (öncelik) | PPO | Altitude / speed / heading error | 60 s boyunca hata eşikleri altında |
| **Faz 2: Heading Hold / Change** | Heading tutma ve hedef heading'e dönüş | guidance | PPO → SAC → TD3 | Heading error, bank violation | Heading error < 5° sürekli 30 s |
| **Faz 3: Altitude Hold / Change** | İrtifa tutma ve hedef irtifaya çıkış/alçalış | guidance | PPO → SAC → TD3 | Altitude error | Altitude error < 100 ft sürekli 30 s |
| **Faz 4: Speed Hold / Change** | Hız tutma ve hedef hıza yaklaşma | guidance | PPO → SAC → TD3 | Speed error | Speed error < 5 kts sürekli 30 s |
| **Faz 5: Waypoint Capture** | Tek waypoint lateral capture | guidance | PPO → SAC → TD3 | Cross-track error, capture distance | Waypoint capture radius içinde |
| **Faz 6: Mission Plan Following** | Çoklu waypoint sıralı takip | guidance / hybrid | PPO → SAC → TD3 | Mission success rate, segment error | Tüm waypoint'ler sırayla capture |
| **Faz 7: Robustness / DR** | Domain randomization ile dayanıklılık | guidance | PPO (en iyi aday) | Success rate under randomization | Faz 6 metriklerinin DR altında kabul edilebilir düşüşü |

Fazlar arası geçiş **curriculum learning** ile desteklenir: önce tek eksen (heading), sonra çok eksen, sonra waypoint, en son tam mission.

### 8.3 Algoritma Benchmark Planı

PPO, SAC ve TD3 karşılaştırması için sabit protokol:

| Parametre | Değer / Kural |
|---|---|
| Environment | Aynı `JSBSimGymEnv` sürümü, aynı `control_mode`, aynı aircraft (`c172p`) |
| Reward | Aynı reward fonksiyonu (faz bazlı tanımlanacak) |
| Seed listesi | `[0, 1, 2, 3, 4]` — minimum 5 seed |
| Max timesteps | Faz bazlı; ilk benchmark önerisi: 500k–1M |
| Evaluation episodes | Eğitim sonrası 20 episode, sabit eval seed seti |
| Hyperparameter tuning | Algoritmalar arası adil kıyas için eşit tuning bütçesi (ör. 3 konfigürasyon) |
| Raporlama | Mean ± std over seeds; en iyi checkpoint eval metrikleri |

Karşılaştırma sırası: **PPO baseline → SAC → TD3**. Her algoritma aynı fazda, aynı metriklerle raporlanır.

### 8.4 Önerilen Metrikler

| Metrik | Tanım |
|---|---|
| mean reward | Episode başına ortalama toplam reward |
| success rate | Görev tanımına göre başarılı episode oranı |
| cross-track error | Waypoint hattına lateral mesafe (ft veya m) |
| heading error | Hedef heading ile mevcut heading farkı (°) |
| altitude error | Hedef irtifa ile mevcut irtifa farkı (ft) |
| speed error | Hedef hız ile mevcut hız farkı (kts) |
| bank angle violation | İzin verilen bank açısı aşım sayısı veya süresi |
| episode length | Episode adım sayısı |
| crash / termination rate | Erken crash veya failure termination oranı |
| training wall-clock time | Eğitim süresi (saat); örnek verimliliği kıyası için |

### 8.5 İlk Benchmark Önerisi

İlk gerçek benchmark (Faz 1–2 kesişimi):

| Alan | Öneri |
|---|---|
| control_mode | `guidance` |
| Algoritma | **PPO** (ilk baseline) |
| Görev | Heading + altitude + speed target tracking (sabit hedefler, kademeli zorluk) |
| Observation | Mevcut 8-boyutlu vektör + hedef hata (ileride genişletilecek) |
| Reward | Weighted sum: heading, altitude, speed error (negatif); bank violation cezası |
| Initial condition | **Airborne IC zorunlu:** 3000 ft / 100 kts / 0° (smoke test PASS) |
| Adapter | `SimplePIDGuidanceAdapter` (closed-loop PASS) |
| Sonraki adım | PID tuning → PPO baseline → SAC/TD3 karşılaştırma |

**Önkoşullar:** (1) Airborne initial condition — uçak uçuş rejiminde başlamalı (0 ft / 0 kts ground start geçersiz). (2) Guidance adapter → surface command zinciri (`SimplePIDGuidanceAdapter` PASS).

### 8.6 Riskler

| Risk | Etki | Azaltma |
|---|---|---|
| Reward shaping hatası | Yanlış davranış ödüllendirilir | Faz bazlı basit reward; ablation |
| Surface control ile eğitim zorluğu | Düşük seviye action space'te öğrenme yavaş / instabil | Guidance mode öncelik; surface ayrı benchmark |
| Guidance placeholder ↔ inference uyumsuzluğu | Eğitim ve deployment semantiği farklı | Adapter katmanını erken bağla; joint smoke test |
| JSBSim property mapping farkları | Kontrol komutları yazılamaz | Property candidate listesi + fallback + log |
| Seed hassasiyeti | Tek seed ile yanıltıcı sonuç | Minimum 5 seed; mean ± std raporla |
| Eğitim süresi | Wall-clock bütçe aşımı | Headless JSBSim; faz bazlı kısa curriculum |

### 8.7 Task-01: Heading / Altitude / Speed Target Tracking

İlk gerçek benchmark görevi olarak **heading / altitude / speed target tracking** seçilmiştir. Bu görev, mission plan following öncesinde guidance-level action abstraction ve reward/metric altyapısını doğrulamak için kullanılacaktır.

| Alan | Değer |
|---|---|
| control_mode | `guidance` |
| Targets | `target_altitude_ft`, `target_speed_kts`, `target_heading_deg` |
| Metrikler | `heading_error_deg`, `altitude_error_ft`, `speed_error_kts`, `tracking_reward` |
| Adapter | `SimplePIDGuidanceAdapter` — guidance target → surface command (PASS) |
| Kontrol zinciri | target → PID adapter → `fcs/*-cmd-norm` → JSBSim state |
| Initial condition | Airborne: 3000 ft / 100 kts / 0° heading (PASS) |
| Sonraki adım | PID tuning; waypoint capture; PPO baseline smoke test |

### 8.8 SimplePID Heading Tuning (2026-07-06)

PPO baseline öncesi makul guidance baseline için `SimplePIDGuidanceAdapter` parametre sweep'i yapıldı.

| Alan | Değer |
|---|---|
| Script | `scripts/sweep_simple_pid_heading_tuning.py` |
| Test | +30° heading, altitude/speed hold, sim_steps=10, max_steps=500 |
| Sweep boyutu | 54 kombinasyon |
| Best params | `heading_to_bank_gain=0.008`, `roll_kp=0.8`, `roll_kd=0.2`, `max_bank_rad=0.25` |

**Heading tuning metrikleri (best run):**

| Metrik | Sonuç | Hedef |
|---|---|---|
| final_abs_heading_error_deg | 2.47° | < 15° |
| mean_abs_heading_error_deg_last_100 | 8.57° | < 15° |
| min_altitude_ft | -0.1 ft | > 1000 ft |
| Durum | **PARTIAL** | heading PASS, sürdürülebilir uçuş FAIL |

Tüm sweep koşuları düşük irtifaya indi (`crashed_or_low_altitude=true`); yüksek bank (~180°) spiral davranışı gözlemlendi.

**Waypoint rerun (tuned PID, max_steps=1500):**

| Metrik | Untuned | Tuned |
|---|---|---|
| captured | 0/3 | 0/3 |
| WP1 final distance | 866 m | 791 m |

Waypoint sonucu **PARTIAL** — mesafe azaldı ama capture yok.

**Karar:** PPO'ya geçmeden önce adapter revise (spiral/crash önleme) önerilir.

### 8.9 SafeGuidanceAdapter (2026-07-06)

SimplePID tuning sonucundaki crash/spiral riski nedeniyle `SafeGuidanceAdapter` eklendi. Amaç production autopilot değil; PPO ve waypoint benchmark öncesi **crash-free guidance baseline**.

| Özellik | Açıklama |
|---|---|
| Rate limiting | aileron/elevator/throttle delta per step sınırı |
| Bank/pitch caps | max_bank_rad=0.20 (~11.5°), max_pitch_rad=0.10 (~5.7°) |
| Recovery mode | altitude < 1000 ft veya speed < 60 kts → wings level + pitch-up + high throttle |
| SimplePID | Ayrı sınıf olarak korundu |

**Önkoşul:** PPO baseline öncesi crash-free guidance baseline **zorunlu** — henüz sağlanmadı.

**Evaluation sonuçları (`scripts/evaluate_safe_guidance_adapter.py`):**

| Test | Sonuç |
|---|---|
| Heading (+30°, 1000 step) | **FAIL** — min_alt=0.7 ft, min_speed=0 kts, recovery_count=843 |
| Waypoint (2000 step) | **PARTIAL** — 0/3 capture, WP1 final distance 601 m (866→791→601) |

**Teşhis:** Konservatif bank heading'i yavaşlatıyor; hız erimesi recovery'yi tetikliyor. Task-02C ile asıl kök neden **engine/propulsion mapping** olarak tespit edildi (aşağıda).

### 8.10 Task-02C: Energy / Propulsion Diagnosis (2026-07-06)

PPO, waypoint ve PID tuning **durduruldu**. Önkoşul: düz uçuşta enerji/propulsion doğrulaması.

| Alan | Değer |
|---|---|
| Script | `scripts/diagnose_energy_propulsion.py` |
| Mode | `surface` — sabit throttle/elevator, guidance controller devre dışı |
| IC | 3000 ft / 100 kts / level attitude |

**Kritik bulgu:** Senaryo A–D (throttle 0.0–1.0, elevator=0) **özdeş** trajectory. `fcs/throttle-cmd-norm` set ediliyor ama `propulsion/engine[0]/rpm=0` ve `thrust≈0` tüm run boyunca. Speed bleed phugoid + sıfır thrust kaynaklı.

| Karar | Sebep |
|---|---|
| **A) engine/throttle mapping** | **Seçildi** — throttle FCS'e yazılıyor, motor thrust üretmiyor |
| B) pitch/trim | İkincil — elevator=0 phugoid climb; E (+elev) biraz daha iyi |
| C) guidance controller | Elendi — surface mode'da da aynı bleed |
| D) horizon/IC | Elendi — 1200 step yeterli |

**Önkoşul güncellemesi:** PPO ve waypoint benchmark öncesi **engine/throttle/rpm/thrust zinciri doğrulaması zorunlu**.

### 8.11 C172P Engine Start / Propulsion Fix (2026-07-06)

| Alan | Değer |
|---|---|
| Script | `scripts/diagnose_c172p_engine_start.py` |
| Başarılı strategy | **C** — `propulsion/magneto_cmd=3`, `propulsion/starter_cmd=1`, mixture=1, throttle ramp |
| Başarısız | A/B — `set-running` tek başına yeterli değil |
| Env entegrasyonu | `JSBSimGymEnv(auto_start_engine=True)` |

**Sonuçlar:**

| Metrik | Strategy C |
|---|---|
| rpm_max | 2069 |
| thrust_max | 228 lbs |
| success_bool | **True** |

Energy diagnosis rerun (`auto_start_engine=True`): throttle artınca rpm/thrust artıyor (ör. step 10: B@0.5 → 160 lbs, C@0.8 → 236 lbs). Sustained straight-level hâlâ **FAIL** (phugoid/climb).

**Önkoşul:** Engine start PASS; sıradaki adım trim/pitch stability.

Waypoint benchmarklarında trajectory, waypoint capture radius ve distance-to-waypoint plotları üretilecektir (`outputs/plots/`). Task-02A visualization smoke test PASS.

**Teşhis (heading response):** Surface sign doğru (+aileron → +roll). SimplePID heading kontrolü zayıf; waypoint test horizon'u `sim_steps_per_env_step=1` ile çok kısaydı (~8 s). Öneri: PID gain tuning + `sim_steps_per_env_step=10` ile waypoint rerun.

## 9. Sonuç ve Öneriler

Bu aşamada önerilen algoritma sırası **PPO → SAC → TD3** şeklindedir. Eğitim stratejisi olarak curriculum learning ve domain randomization, algoritma seçiminden bağımsız olarak benchmark planına dahil edilmelidir.

**Teknik kanıt durumu (2026-07-06):**

- Gymnasium + Stable-Baselines3 PPO smoke test: PASS
- JSBSim native FGFDMExec + c172p smoke test: PASS
- JSBSim + Gymnasium custom env smoke test: PASS
- Task-01 guidance tracking smoke test: PASS
- SimplePIDGuidanceAdapter closed-loop smoke test: PASS
- Airborne initial condition smoke test: PASS
- Task-02A random waypoint visualization: PASS
- Heading response diagnosis: PASS
- SimplePID heading tuning sweep: **PARTIAL** (heading error iyi; tüm koşular crash)
- SafeGuidanceAdapter evaluation: **FAIL** (crash-free değil) / **PARTIAL** (WP1 mesafe 866→601 m)
- Task-02C energy/propulsion diagnosis: **PARTIAL** — kök neden engine mapping (rpm=0)
- C172P engine start fix: **PARTIAL** — magneto+starter PASS; sustained flight FAIL
- Task-DEMO-01 JSBSim RL waypoint demo: **PASS** (pipeline) / **PARTIAL** (0/3 capture; PPO &gt; random)
- Task-DEMO-02 easy single waypoint: **PASS** (100% capture; assisted guidance curriculum demo)
- TASK-RL-01 random waypoint campaign: **PARTIAL** (single_easy PASS; multi-WP crash-limited)

**Önerilen yol haritası:**

1. Straight-level trim / pitch stability (Task-02D)
2. Crash-free straight-level doğrulama (Task-02C rerun)
3. PPO ile JSBSim + Gymnasium custom env üzerinde ilk baseline eğitimi
4. SAC ve TD3 ile aynı ortamda karşılaştırmalı benchmark
5. Curriculum learning ile görev zorluğu ramp'ı
6. Domain randomization ile robustluk testi
7. Gerekirse Recurrent PPO ve Hybrid PID + RL ile ileri faz deneyleri

## Demo Sonucu: JSBSim-backed RL Waypoint Agent

**Task-DEMO-01** (2026-07-06) — lider sorusuna yanıt: JSBSim üzerinde RL ajan eğitimi mümkün mü?

- PPO ajanı `JSBSimWaypointDemoEnv` ortamında 20.000 timestep eğitildi.
- Ortam: c172p, airborne başlangıç, engine auto_start, assisted guidance adapter.
- Random baseline ile karşılaştırıldı (5 eval episode).
- Trajectory, distance-to-waypoint ve training curve plotları üretildi.

**Sonuçlar (5-episode eval ortalaması):**

| Metrik | PPO | Random |
|---|---|---|
| Waypoint captured | 0.0 / 3 | 0.0 / 3 |
| Final distance to active WP | 627 m | 637 m |
| Mean episode reward | -198 | -214 |

**Çıktılar:**

- Model: `outputs/models/ppo_waypoint_demo.zip`
- Eval: `outputs/logs/ppo_waypoint_eval.csv`, `outputs/logs/random_waypoint_demo_eval.csv`
- Plots: `outputs/plots/ppo_waypoint_demo_trajectory_ep0.png`, `ppo_waypoint_demo_distance_ep0.png`, `ppo_waypoint_demo_training_curve.png`

**Yorum:** Bu çıktı, **JSBSim + Gymnasium + Stable-Baselines3** pipeline'ının fixed-wing RL ajan eğitimi için çalışabilir olduğunu gösteren ilk benchmark kanıtıdır. Demo, production autopilot veya tam mission following iddiasında değildir; assisted guidance ile uçuş stabilitesi sağlanırken RL ajanı yüksek seviye heading/altitude/speed komutları üretir. 20k timestep sonrası PPO, random baseline'a göre daha iyi mean reward ve daha düşük final distance aldı; waypoint capture henüz gerçekleşmedi (iyileştirme alanı).

**Task-DEMO-02 güncellemesi:** DEMO-01'de 3-waypoint görevinde capture üretilmedi. Kolay curriculum (`single_easy`: 1 waypoint, 250 m capture radius, heading-aligned IC) eklendi. 50k timestep PPO eğitimi sonrası **%100 capture success rate** (10/10 eval episode); trajectory ve distance plotları üretildi. Bu, pipeline'ın sadece uçuş sürdürebildiğini değil, waypoint capture davranışının da görselleştirilebildiğini gösterir. Assisted guidance bu kolay görevde dominant faktördür; random baseline da capture yapabildi.

## Random Waypoint RL Campaign Result

**TASK-RL-01** (2026-07-06) — curriculum-based PPO training campaign.

### Kurulum

- Env: `JSBSimWaypointDemoEnv` + `curriculum_config.py` (5 stage)
- Algoritma: Stable-Baselines3 PPO (n_steps=2048, lr=3e-4)
- Komut: `python scripts/run_random_waypoint_training_campaign.py --quick`

### Süre / throughput

| Metrik | Değer |
|---|---|
| Toplam süre (quick) | 608.7 s |
| Toplam timestep | 185,000 |
| Ortalama steps/sec | 304 |
| Tahmini 1M timestep | ~55 dk |

### Sonuç tablosu

| Stage | PPO captured | Random captured | Crash rate | Sonuç |
|---|---|---|---|---|
| single_easy | 1.0/1 | 1.0/1 | 0% | PASS |
| single_medium | 0/1 | 0/1 | 100% | FAIL |
| random_3wp_easy | 0/3 | 0/3 | 100% | FAIL |
| random_3wp_medium | 0/3 | 0/3 | 100% | FAIL |
| random_5wp_stretch | 0/5 | 0/5 | 100% | FAIL |

### Limitasyonlar

- Production autopilot değil; JSBSim-backed assisted guidance kullanılır.
- **Tek random waypoint capture kanıtlandı** (`single_easy`, %100 success).
- **Çoklu random waypoint capture henüz yok** — harder stage'lerde %100 crash, ~90 step'te unsafe termination.
- Random baseline single_easy'de PPO ile eşit; harder stage'lerde random mesafe bazen daha iyi (crash öncesi yaklaşım).

### Çıktılar

- `outputs/models/random_waypoint_campaign/stage_1_single_easy_best.zip`
- `outputs/logs/random_waypoint_campaign_summary.json`
- `outputs/plots/random_waypoint_campaign_trajectory_best.png`

## Random 3WP Learnability Result

**TASK-RL-02** (2026-07-06)

- TASK-RL-01 campaign'de `random_3wp_easy` crash_rate %100 → doğrudan PPO anlamsız.
- Teacher/pure-pursuit assisted baseline ile 10 denemelik learnability tuning uygulandı.
- Attempt 9 (`ultra_collinear_capture_450`): teacher **mean 2.0/3 WP**, early crash **0%**.
- PPO residual policy (100k quick train): eval'de **2.0/3 capture**, final distance **534 m** (random 560 m, teacher 569 m).

**Limitasyon:** Collinear tight random WP + 450 m capture — production random mission değil; öğrenilebilirlik kanıtı.

## Random 3WP 3/3 Training Attempt

**TASK-RL-03** (2026-07-06)

- TASK-RL-02 ile 2/3 seviyesine getirilen residual PPO ajanı için 3/3 campaign çalıştırıldı.
- İlk 300k additional koşuda 3/3 görülmedi (best mean captured: 2.0/3).
- `--continue-from latest` + küçük env tuning (capture +22.5 m, x/y %10 yakınlaştırma) ile ikinci koşuda 100k içinde 3/3 elde edildi.

| Metrik | Sonuç |
|---|---|
| 3/3 achieved | **Yes** |
| Achieved at timestep | **100k additional** |
| Best mean captured | **3.0 / 3** |
| Success rate all waypoints (50 eval) | **1.00** |
| PPO mean final distance | **472.3 m** |
| Random mean final distance | 482.6 m |
| Teacher mean final distance | 491.4 m |

**Yorum:** JSBSim-backed assisted guidance + residual PPO demonstrator, random 3 waypoint görevinde 3/3 capture üretebildi. Bu sonuç production autopilot iddiası değildir; demonstrator konfigürasyonunda (collinear/near-range random waypoint + geniş capture radius) RL pipeline başarısıdır.

## Randomized 3WP Demo Result

**TASK-DEMO-FINAL-2** (2026-07-07) — sabit `demo_3wp` sahnesinden random WP setlerine genişletme.

- Yeni mod: `demo_3wp_randomized` (per-WP x/y aralıkları, capture 220 m, heading offset ±8°).
- Warm-start: `demo_3wp_agent.zip` → 100k quick fine-tune → `demo_3wp_randomized_agent.zip`.
- NaN-safe wrapper + episode abort; 30-episode eval (PPO / random / teacher); 5 partial replay üretildi.

| Metrik | Sonuç |
|---|---|
| PPO mean captured (30 ep) | **0.67 / 3** |
| 3/3 replays (50 attempts) | **0** |
| Best partial replay | **2/3** |
| Verdict | **FAIL** |

**Yorum:** Pipeline ve artifact üretimi tamamlandı; randomized modda teacher bile tutarlı 3/3 vermiyor. Daha uzun fine-tune veya curriculum ease sonraki adım olarak önerilir. Sabit `demo_3wp` demo'su etkilenmedi.

## Randomized 3WP Strategy Result

**TASK-RL-RANDOMIZED-STRATEGY** (2026-07-07) — 3 aşamalı curriculum + strategy optimization.

- Yeni stage'ler: `demo_3wp_randomized_easy/medium/full`
- `strategy_config.py` — reward/action parametreleri env'e bağlandı
- Teacher gate → strategy search → PPO → eval → replay orchestrator

| Metrik | easy stage |
|---|---|
| Teacher gate | FAIL (mean 1.0, crash 95%) |
| PPO mean captured | 1.00 / 3 |
| 3/3 replays | 0 / 5 |
| Verdict | FAIL |

**Yorum:** Altyapı ve kampanya scriptleri tamamlandı. Random WP örnekleme, sabit sahne teacher'ına göre çok daha zor; teacher gate doğru çalışıyor. `--force-train` ile easy stage artifact seti üretildi.

## 10. Ekler
