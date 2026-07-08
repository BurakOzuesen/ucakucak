# RL Algoritması Benchmark Matrisi

Bağlam: fixed-wing mission plan following, waypoint capture, lateral intercept, bank/heading/altitude/speed kontrolü. Ortam: JSBSim + Gymnasium custom wrapper. Puanlama: 1 düşük, 5 yüksek. *Tuning Zorluğu* için yüksek puan = ayarlaması daha zor.

| Algoritma / Yaklaşım | Action Space Uygunluğu | Fixed-Wing Kontrol Uygunluğu | Sample Efficiency | Stabilite | Tuning Zorluğu | SB3 / Ekosistem Desteği | Proje İçin Rolü | Öncelik | Not |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| PPO | 5 | 5 | 3 | 5 | 2 | 5 | Ana baseline / ilk üretim adayı | 1 | On-policy; SB3 smoke test PASS; continuous control için güvenli başlangıç |
| SAC | 5 | 4 | 4 | 4 | 4 | 5 | İkinci güçlü aday | 2 | Off-policy; sürekli aksiyon; entropy regularization ile keşif |
| TD3 | 5 | 4 | 4 | 4 | 4 | 5 | Continuous control karşılaştırma adayı | 3 | Deterministic policy; SAC/DDPG alternatifi |
| Hybrid PID + RL | 5 | 5 | 4 | 5 | 3 | 3 | Güvenli başlangıç / residual policy veya teacher | 4 | Klasik kontrol + RL residual; erken uçuş stabilitesi |
| Recurrent PPO (RNN-PPO) | 5 | 4 | 2 | 3 | 5 | 3 | İleri faz: partial observability / geçmiş bağımlılığı | 5 | sb3-contrib; waypoint sırası ve gecikmeli gözlem için |
| Curriculum Learning | 5 | 5 | 4 | 4 | 3 | 2 | Eğitim stratejisi (algoritmadan bağımsız) | 6 | Kolay görev → zor görev; mission complexity ramp |
| Domain Randomization | 5 | 4 | 3 | 4 | 4 | 2 | Eğitim stratejisi: sim robustness | 7 | Rüzgar, mass, delay randomizasyonu; custom wrapper |
| Behavior Cloning / IL | 4 | 3 | 5 | 3 | 4 | 2 | Warm-start / expert demo (varsa) | 8 | PID veya pilot trace mevcutsa hızlandırıcı |
| DDPG | 5 | 3 | 3 | 2 | 5 | 5 | Düşük öncelikli baseline | 9 | TD3/SAC'e göre daha az stabil |
| A2C | 4 | 2 | 2 | 3 | 3 | 5 | Düşük öncelikli baseline | 10 | Discrete-leaning; fine continuous control için zayıf |

## Öncelik Özeti

1. **PPO** — ilk üretim baseline
2. **SAC** — ikinci aday
3. **TD3** — karşılaştırma
4. **Hybrid PID + RL** — güvenli başlangıç / residual
5. **Recurrent PPO** — ileri faz (partial observability)
6. **Curriculum Learning** — benchmark planına dahil edilmeli
7. **Domain Randomization** — robustness stratejisi
8. **Behavior Cloning** — opsiyonel warm-start
9. **DDPG** — düşük öncelikli referans
10. **A2C** — düşük öncelikli referans
