# Next Task — F-16 Feasibility Spike

## Amaç

Mevcut C172 randomized 3WP demonstrator hattını bozmadan, JSBSim içinde F-16 modeliyle benzer waypoint tracking demonstrator mümkün mü araştırmak.

## Motivasyon

Uzun vadeli hedef RL ile F-16 benzeri platformlarda daha gelişmiş hava-hava / BVR senaryolarına ilerlemek.
Bu ilk adım sadece F-16 flight dynamics feasibility olacaktır.
Silah, angajman, taktik veya BVR combat logic bu task'a dahil değildir.

## İlk sorular

1. JSBSim data klasöründe F-16 modeli var mı?
2. F-16 load_model çalışıyor mu?
3. Engine/thrust çalışıyor mu?
4. Control property isimleri neler?
5. Elevator/stabilator sign ne?
6. Güvenli initial altitude/speed ne olmalı?
7. Waypoint radius/horizon F-16 için nasıl ölçeklenmeli?
8. AirspeedFirst yaklaşımı aircraft-specific config ile taşınabilir mi?
9. 3D trajectory plot eklenmeli mi?

## Önerilen ilk scriptler

- `scripts/inspect_f16_jsbsim_model.py`
- `scripts/smoke_test_f16_jsbsim.py`
- `scripts/test_f16_airspeed_first_teacher.py`

## Not

Bu task C172 final demo package kilitlendikten sonra açılacak.
