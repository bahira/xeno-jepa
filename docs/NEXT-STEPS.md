# Top 10 must-haves - état au 2026-12-15

Branche : `feat/top10-must-haves`, rebasée sur `origin/main` (`7146f1e`, qui contient le forward
natif à deux couches). Tout ce qui est coché a été exécuté et vérifié en local sous
Windows (MinGW gcc 13, Python 3.10, torch 2.9.1 CPU), sauf mention contraire.

| # | Item | État | Preuve |
|---|------|------|--------|
| 1 | Loader natif partagé (`_native.py`) : build à la demande, cache par hash, `.dll`/`.so` | fait | `tests/test_native_dispatch.py` passe |
| 2 | Dispatch natif branché dans `XenoJepaPredictor.forward` (chemin packed) via `xeno_jepa_forward_bf16_avx2` (2 couches, biais, GELU) | fait | test `test_predictor_native_forward` |
| 3 | `world_model.py` utilise le loader partagé, fonctionne sous Windows, cache invalidé | fait | `native XPv4 active: True` sous Windows |
| 4 | LUT BF16 top-15 triée croissante (compat codec C canonique) | fait | `test_codec_roundtrip_and_sorted_lut` |
| 5 | Test de parité Python ↔ C de la projection native | fait | test `test_native_projection_matches_oracle` |
| 6 | CI : job Windows (MinGW) + exécution du test de dispatch | fait, non vérifié en CI | workflow `ci.yml` |
| 7 | README : statut honnête + instructions Windows | fait | `README.md` |
| 8 | CI pour `xpv4-moe-d128` (build + run + sanitizers) | fait, non vérifié en CI | `.github/workflows/ci.yml` du repo |
| 9 | De-vendorisation XPv4 documentée (provenance + garde-fou anti-dérive) | fait | `README.md` section statut ; hash dans la clé de cache |
| 10 | Carte d'intégration avec les autres repos XENO/XPv4 | fait | `docs/INTEGRATION.md` |

## Ce qui a été vérifié localement

- Builds C scalaires et AVX2 de `core/xeno_jepa.c`, oracle de projection : PASS.
- Moteur monde XPv4 : 32/32 argmax exacts, 0 violation de borne, 98.41 % de pruning.
- `xpv4-moe-d128` : compile avec `-Wall -Wextra -Werror`, 8/8 experts exacts, 0 violation de borne.
- `python tests/test_native_dispatch.py` : 5/5 PASS (codec, projection, predictor, SIGReg, world memory).

## Non vérifié / risque résiduel

- Les deux workflows GitHub Actions n'ont pas pu être exécutés ici : le job Windows et le job
  `xpv4-moe-d128` sont écrits et cohérents avec les commandes locales, mais leur premier run
  reste à confirmer.
- `core/xeno_xpv4_world.h` n'a pas d'upstream exact identifié : c'est une adaptation vendored,
  pas un clone d'un fichier d'un repo `xpv4-*`. La dé-vendorisation complète (dépendance réelle)
  reste à faire quand une source canonique sera choisie.
- `-mavx2 -mfma` est activé dès que le CPU annonce AVX2 ; pas de détection FMA séparée.
