# Kaynak Referansları

Bu dosya benchmark raporu için kaynak ve kanıt notlarını toplar. URL'ler final raporda doğrulanacaktır.

## JSBSim

- Resmi site / dokümantasyon: https://jsbsim.sourceforge.net/
- GitHub: https://github.com/JSBSim-Team/jsbsim
- Python paketi: `pip install jsbsim` — PyPI wheel (Windows + Python 3.12 doğrulandı)
- Proje kanıtı: `scripts/smoke_test_jsbsim_native.py` PASS; `c172p` load + `run_ic` + `run()`

**Notlar:**

- Fixed-wing FDM için endüstri standardına yakın açık kaynak çözüm
- Headless eğitim için uygun; görselleştirme zayıf (ayrı araç gerekir)
- Python binding (`FGFDMExec`) native smoke test ile doğrulandı
- Aircraft / engine / systems data paket wheel içinde gelir (`c172p` mevcut)
- **Karar:** Ana eğitim omurgası

## Gymnasium

- Resmi dokümantasyon: https://gymnasium.farama.org/
- GitHub: https://github.com/Farama-Foundation/Gymnasium

**Notlar:**

- `reset` / `step` API standardı; custom env wrapper için ana arayüz
- `Box` observation/action space ile sürekli kontrol desteklenir
- Farama ekosistemi aktif bakımda
- Proje kanıtı: `JSBSimGymEnv` smoke test PASS (`scripts/smoke_test_jsbsim_gym_env.py`)

## Stable-Baselines3

- Resmi dokümantasyon: https://stable-baselines3.readthedocs.io/
- GitHub: https://github.com/DLR-RM/stable-baselines3

**Notlar:**

- PPO, SAC, TD3 dahil olmak üzere continuous control algoritmaları desteklenir
- Python 3.10+ (3.12 destekli) — proje ortamında 2.9.0 kurulu
- Proje kanıtı: CartPole-v1 PPO smoke test PASS (`scripts/smoke_test_gym_sb3.py`)
- Hyperparameter ve callback ekosistemi olgun

## JSBGym / JSBSim Wrappers

- GitHub (örnek): https://github.com/Hawkeye2O1/JSBGym
- Alternatif wrapper projeleri JSBSim + Gym/Gymnasium köprüsü olarak incelenecek

**Notlar:**

- JSBSim + Gymnasium benzeri referans implementasyon olarak değerli
- Observation/reward tasarımı için örnek alınabilir
- Bakım durumu projeden projeye değişir; doğrudan bağımlılık yerine referans tercih edildi
- **Karar:** Referans; custom `JSBSimGymEnv` ile ilerleniyor

## gym-jsbsim

- GitHub: https://github.com/goodfeli/gym-jsbsim (tarihsel referans)

**Notlar:**

- Eski OpenAI Gym API'sine dayalı; Gymnasium uyumluluğu belirsiz
- Bakım aktivitesi düşük; Python 3.12 uyumluluğu riskli
- Tarihsel referans olarak matriste tutuldu
- **Karar:** Üretim omurgası olarak önerilmez

## PX4 + Gazebo

- PX4 simulation docs: https://docs.px4.io/main/en/simulation/
- Gazebo: https://gazebosim.org/docs
- PX4 GitHub: https://github.com/PX4/PX4-Autopilot

**Notlar:**

- SITL, HITL ve görsel doğrulama için güçlü ekosistem
- Fixed-wing modelleri mevcut; autopilot stack entegrasyonu zengin
- RL headless training için kurulum ağır; ROS/Gazebo bağımlılıkları
- **Karar:** İlk eğitim omurgası değil; doğrulama ve demonstrasyon katmanı

## Flightmare

- Proje / docs: https://github.com/uzh-rpg/flightmare
- Paper: RPG Flightmare (quadrotor simulation framework)

**Notlar:**

- Quadrotor ve vision-tabanlı RL için güçlü; Unity renderer entegrasyonu
- Fixed-wing mission plan following için model/env desteği sınırlı
- Kurulum ve GPU/renderer bağımlılığı headless batch training'i zorlaştırır
- **Karar:** Bu proje için düşük öncelik

## AirSim

- GitHub / docs: https://github.com/microsoft/AirSim
- Microsoft AirSim dokümantasyonu (arşiv durumu kontrol edilecek)

**Notlar:**

- Görsel simülasyon ve photorealistic render için güçlü
- Unreal Engine bağımlılığı; headless RL training maliyeti yüksek
- Microsoft tarafından arşivlendi (2022); bakım ve güncel Python uyumluluğu riski
- **Karar:** Görsel demo için değerlendirilebilir; ana omurga değil

## RL Algorithm References

- PPO: Schulman et al., "Proximal Policy Optimization Algorithms" — https://arxiv.org/abs/1707.06347
- SAC: Haarnoja et al., "Soft Actor-Critic" — https://arxiv.org/abs/1801.01290
- TD3: Fujimoto et al., "Addressing Function Approximation Error in Actor-Critic Methods" — https://arxiv.org/abs/1802.09477
- Stable-Baselines3 docs: https://stable-baselines3.readthedocs.io/
- Recurrent PPO: sb3-contrib — https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html

**Notlar:**

- Algoritma öncelik sırası: PPO → SAC → TD3 (bkz. `tables/rl_algorithm_matrix.md`)
- Curriculum learning ve domain randomization için ayrı kaynaklar final raporda eklenecek
- Tüm atıflar final teslimde doğrulanacak

## Proje İçi Kanıt Dosyaları

| Kanıt | Dosya |
|---|---|
| Kurulum logu | `notes/setup_log.md` |
| Sim ortamı matrisi | `tables/sim_environment_matrix.md` |
| Algoritma matrisi | `tables/rl_algorithm_matrix.md` |
| Native JSBSim smoke test | `scripts/smoke_test_jsbsim_native.py` |
| Gymnasium env smoke test | `scripts/smoke_test_jsbsim_gym_env.py` |
| RL stack smoke test | `scripts/smoke_test_imports.py`, `scripts/smoke_test_gym_sb3.py` |
