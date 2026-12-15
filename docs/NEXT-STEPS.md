# Top 10 must-haves - état au 2026-12-15

Branche : `feat/top10-must-haves` (PR draft #1), rebasée sur `origin/main` (`7146f1e`). Tout ce
qui est coché a été exécuté et vérifié en local sous Windows (MinGW gcc 13, Python 3.10,
torch 2.9.1 CPU), sauf mention contraire.

| # | Item | État | Preuve |
|---|------|------|--------|
| 1 | Loader natif partagé (`_native.py`) : build à la demande, cache par hash, `.dll`/`.so` | fait | `tests/test_native_dispatch.py` passe |
| 2 | Dispatch natif du predictor : forward 2 couches, biais et GELU via `xeno_jepa_forward_bf16_avx2` | fait | test `test_predictor_native_forward` |
| 3 | `world_model.py` utilise le loader partagé, fonctionne sous Windows, cache invalidé | fait | `native XPv4 active: True` sous Windows |
| 4 | LUT BF16 top-15 triée croissante (compat codec C canonique) | fait | `test_codec_roundtrip_and_sorted_lut` |
| 5 | Parité Python ↔ C de la projection native | fait | test `test_native_projection_matches_oracle` |
| 6 | SIGReg natif en C (`xeno_jepa_sigreg_bf16`) + oracle indépendant + parité Python | fait | test C (scalaire et AVX2), `test_sigreg_native_parity` |
| 7 | Autograd préservé : le chemin natif est inference-only, le training garde tous les gradients | fait | `test_training_mode_gradients` |
| 8 | Comparaison XPv4 vs oracle sur plusieurs distributions | fait | `tests/test_xpv4_world.c` (5 distributions) |
| 9 | Packaging installable (`pyproject.toml`, version 0.2.0) et CI qui l'installe | fait, CI à confirmer | `pip install --dry-run .` → `Would install xeno-jepa-0.2.0` |
| 10 | CI : job Windows (MinGW) + tests de dispatch | fait, vert sur PR #1 | run `49541272286` |

## Comparaison XPv4 vs oracle par distribution (N=65536, D=128, 32 requêtes)

| Distribution | Argmax exact | Violations de borne | Erreur Gibbs | Pruning |
|---|---|---|---|---|
| clustered (blocs contigus) | 32/32 | 0 | 0 | 99.61 % |
| low-rank | 32/32 | 0 | 0 | 99.61 % |
| sparse (8 dims) | 32/32 | 0 | 0 | 40.31 % |
| uniform | 32/32 | 0 | 0 | **0 %** |
| heavy-tail (Cauchy) | 32/32 | 0 | 0 | **0 %** |

Conclusion honnête : l'exactitude tient toujours, mais le pruning dépend de la structure des
données. Sur du bruit uniforme ou à queues lourdes, les bornes XPv4 n'apportent rien ; XPv4 est
pertinent pour des latents clusterisés ou de faible rang. Deuxième constat : le pruning
s'effondre (99.6 % → 7 %) si les voisins d'un chunk ne sont pas localement cohérents - la
localité des données fait partie du contrat.

## Non vérifié / risque résiduel

- Notebook T4 : non exécutable hors Colab (chemins `/content`, `/tmp`, `cc`), et la tentative
  locale via Jupyter s'arrête sur un conflit de DLL torch/MinGW à l'import dans le kernel.
  Sa logique Python est couverte par `tests/test_native_dispatch.py`. Les mesures T4 réelles
  restent à faire sur une vraie session GPU.
- Les deux workflows GitHub Actions (job Windows, job `xpv4-moe-d128`) : le job Windows est
  vert sur PR #1 ; celui de `xpv4-moe-d128` est déjà vert sur `main`.
- `core/xeno_xpv4_world.h` n'a pas d'upstream exact identifié : c'est une adaptation vendored,
  pas un clone d'un fichier d'un repo `xpv4-*`. La dé-vendorisation complète reste à faire quand
  une source canonique sera choisie.
- `-mavx2 -mfma` est activé dès que le CPU annonce AVX2 ; pas de détection FMA séparée.
- Q6/Q8 (perplexité 14,86×/22,50×) et l'intégration llama.cpp sur un vrai modèle ne sont pas
  traités ici : ils demandent un modèle réel et des mesures de perplexité, pas ce repo.
