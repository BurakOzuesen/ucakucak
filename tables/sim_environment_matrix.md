# Simülasyon Ortamı Benchmark Matrisi

| Sim Ortamı | Fixed-Wing Uygunluğu | RL API Uyumu | Headless Eğitim | Kurulum Kolaylığı | Görselleştirme | Bakım Durumu | Proje Uygunluğu | Not |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| JSBSim | 5 | 3 | 5 | 4 | 2 | 4 | 5 | Ana aday |
| JSBGym / JSBSim Wrapper | 4 | 4 | 5 | 3 | 2 | 3 | 4 | Referans alınabilir |
| gym-jsbsim | 4 | 3 | 5 | 2 | 2 | 2 | 3 | Eski olabilir |
| PX4 + Gazebo | 4 | 2 | 3 | 2 | 5 | 5 | 3 | SITL/doğrulama için |
| Flightmare | 2 | 4 | 4 | 2 | 5 | 3 | 2 | Daha çok quadrotor/vision |
| AirSim | 2 | 3 | 3 | 2 | 5 | 2 | 2 | Bakım riski |

---

## Risk / Gerekçe Notları

### JSBSim değerlendirme notu

- **Güçlü taraf:** Fixed-wing FDM doğruluğu; headless eğitim; `pip install jsbsim` ile Windows kurulumu; Python binding smoke test PASS
- **Zayıf taraf:** Hazır Gymnasium env yok; custom wrapper gerekir; görselleştirme ayrı araç ister
- **Bu proje için rol:** Ana eğitim omurgası — `FGFDMExec` + `JSBSimGymEnv`
- **Risk:** Property mapping farklılıkları; reward/observation tasarımı tamamen custom
- **Karar:** **Seçildi** — ana simülasyon katmanı

### JSBGym / JSBSim Wrapper değerlendirme notu

- **Güçlü taraf:** JSBSim + Gym/Gymnasium köprüsü için hazır örnek; observation/reward pattern referansı
- **Zayıf taraf:** Bakım durumu değişken; proje ihtiyaçlarına (guidance mode) tam uymayabilir
- **Bu proje için rol:** Referans implementasyon; custom env tasarımında örnek alınacak
- **Risk:** Doğrudan fork/dependency ile sürüm uyumsuzluğu
- **Karar:** **Referans** — custom `JSBSimGymEnv` ile ilerleniyor

### gym-jsbsim değerlendirme notu

- **Güçlü taraf:** JSBSim + Gym entegrasyonunun erken örneği; tarihsel benchmark değeri
- **Zayıf taraf:** Eski Gym API; düşük bakım; Python 3.12 uyumluluğu belirsiz
- **Bu proje için rol:** Tarihsel karşılaştırma; matriste tutuldu ama kullanılmıyor
- **Risk:** Kurulum hatası veya deprecated API
- **Karar:** **Elendi** — üretim omurgası olarak önerilmez

### PX4 + Gazebo değerlendirme notu

- **Güçlü taraf:** SITL/HITL; görsel doğrulama; gerçek autopilot stack; fixed-wing modelleri
- **Zayıf taraf:** Kurulum ağır; ROS/Gazebo bağımlılığı; RL headless batch training maliyeti yüksek
- **Bu proje için rol:** Eğitim sonrası doğrulama ve demonstrasyon katmanı
- **Risk:** Entegrasyon karmaşıklığı; eğitim süresi ve CI maliyeti
- **Karar:** **İkincil** — ilk eğitim omurgası değil; SITL doğrulama için

### Flightmare değerlendirme notu

- **Güçlü taraf:** Quadrotor/vision RL için hızlı sim; Unity renderer; Gymnasium benzeri API
- **Zayıf taraf:** Fixed-wing mission following desteği sınırlı; renderer bağımlılığı
- **Bu proje için rol:** Bu proje kapsamı dışında; matriste alternatif olarak listelendi
- **Risk:** Yanlış platform seçimi ile gereksiz entegrasyon maliyeti
- **Karar:** **Düşük öncelik** — fixed-wing mission following için uygun değil

### AirSim değerlendirme notu

- **Güçlü taraf:** Photorealistic görsel simülasyon; çoklu araç desteği
- **Zayıf taraf:** Unreal Engine bağımlılığı; Microsoft arşiv kararı (2022); headless RL zor
- **Bu proje için rol:** Opsiyonel görsel demo; ana eğitim değil
- **Risk:** Bakım durumu ve güncel Python/UE uyumluluğu belirsiz
- **Karar:** **Elendi (ana omurga)** — bakım riski yüksek
